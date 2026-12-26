//! A tiny fork-join pool for the browser: extra Web Workers share this module's memory and run `worker_loop`.
//! Without threads (or natively, where whole spots run in parallel instead) `run` is a plain loop.

#[cfg(not(all(target_arch = "wasm32", target_feature = "atomics")))]
pub fn run(parts: usize, f: &(dyn Fn(usize) + Sync)) { for i in 0..parts { f(i); } }
#[cfg(not(all(target_arch = "wasm32", target_feature = "atomics")))]
pub fn threads() -> usize { 1 }

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
pub use shared::*;

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
mod shared {
    use core::arch::wasm32::{memory_atomic_notify, memory_atomic_wait32};
    use std::sync::atomic::{Ordering::*, *};
    const IDLE: usize = usize::MAX / 2; // NEXT value between jobs: late workers find nothing to do
    static GEN: AtomicI32 = AtomicI32::new(0);
    static NEXT: AtomicUsize = AtomicUsize::new(IDLE);
    static TOTAL: AtomicUsize = AtomicUsize::new(0);
    static DONE: AtomicUsize = AtomicUsize::new(0);
    static JOB: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
    static WORKERS: AtomicUsize = AtomicUsize::new(0);

    pub fn threads() -> usize { WORKERS.load(Relaxed) + 1 }

    fn drain() {
        loop {
            let i = NEXT.fetch_add(1, AcqRel);
            if i >= TOTAL.load(Acquire) { return; }
            // the job outlives this call: `run` waits for DONE before it returns
            let f: &(dyn Fn(usize) + Sync) = unsafe { std::mem::transmute([JOB[0].load(Acquire), JOB[1].load(Acquire)]) };
            f(i);
            DONE.fetch_add(1, AcqRel);
        }
    }

    pub fn run(parts: usize, f: &(dyn Fn(usize) + Sync)) {
        if parts < 2 || threads() == 1 { for i in 0..parts { f(i); } return; }
        let p: [usize; 2] = unsafe { std::mem::transmute(f) };
        JOB[0].store(p[0], Release);
        JOB[1].store(p[1], Release);
        TOTAL.store(parts, Release);
        DONE.store(0, Release);
        NEXT.store(0, Release);
        GEN.fetch_add(1, AcqRel);
        unsafe { memory_atomic_notify(GEN.as_ptr(), u32::MAX); }
        drain();
        while DONE.load(Acquire) < parts { std::hint::spin_loop(); }
        NEXT.store(IDLE, Release);
    }

    #[no_mangle]
    pub extern "C" fn worker_loop() {
        WORKERS.fetch_add(1, AcqRel);
        let mut seen = GEN.load(Acquire);
        loop {
            // matrix products come in quick succession: spin briefly before sleeping
            let mut k = 0;
            while GEN.load(Acquire) == seen {
                k += 1;
                if k > 20_000 { unsafe { memory_atomic_wait32(GEN.as_ptr(), seen, -1); } } else { std::hint::spin_loop(); }
            }
            seen = GEN.load(Acquire);
            drain();
        }
    }
}
