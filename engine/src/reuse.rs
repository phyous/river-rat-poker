//! Keeps freed buffers for the next request on the same thread. The solver asks for the same few sizes millions of times; musl's
//! allocator hands each one back to the system, so every buffer came back as cold, zeroed pages (over a billion page faults an hour).
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::UnsafeCell;

pub struct Reuse;
const LO: u32 = 10; // 1 KB
const HI: u32 = 27; // 128 MB
const KEEP: usize = 48; // free buffers kept per size and thread
#[derive(Clone, Copy)]
struct List { head: *mut u8, n: usize }
thread_local! { static FREE: UnsafeCell<[List; (HI - LO + 1) as usize]> = const { UnsafeCell::new([List { head: std::ptr::null_mut(), n: 0 }; (HI - LO + 1) as usize]) }; }

fn class(l: &Layout) -> Option<(usize, Layout)> {
    if l.size() < 1 << LO || l.size() > 1 << HI || l.align() > 64 { return None; }
    let s = l.size().next_power_of_two();
    Some(((s.trailing_zeros() - LO) as usize, unsafe { Layout::from_size_align_unchecked(s, 64) }))
}

unsafe impl GlobalAlloc for Reuse {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let Some((c, big)) = class(&l) else { return System.alloc(l) };
        let p = FREE.try_with(|f| { let f = &mut (*f.get())[c]; let p = f.head; if !p.is_null() { f.head = *(p as *mut *mut u8); f.n -= 1; } p }).unwrap_or(std::ptr::null_mut());
        if p.is_null() { System.alloc(big) } else { p }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if class(&l).is_none() { return System.alloc_zeroed(l); }
        let p = self.alloc(l);
        if !p.is_null() { p.write_bytes(0, l.size()); }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        let Some((c, big)) = class(&l) else { return System.dealloc(p, l) };
        let kept = FREE.try_with(|f| { let f = &mut (*f.get())[c]; if f.n >= KEEP { return false; } *(p as *mut *mut u8) = f.head; f.head = p; f.n += 1; true }).unwrap_or(false);
        if !kept { System.dealloc(p, big); }
    }
}
