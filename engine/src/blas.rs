//! Matrix multiply: Apple Accelerate natively, a small SIMD-friendly kernel elsewhere (wasm).
//! All matrices are row-major. C = op(A) * B (+ C when `acc`).

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(o: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, al: f32, a: *const f32, lda: i32, b: *const f32, ldb: i32, be: f32, c: *mut f32, ldc: i32);
}

/// A is m x k (or k x m if ta), B is k x n, C is m x n.
/// Accelerate runs on a coprocessor shared by a whole cluster of cores: fastest for a few threads,
/// but it does not scale. With many solver threads each core's own vector unit wins (RR_NEON=1).
#[cfg(target_os = "macos")]
pub fn gemm(ta: bool, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32], acc: bool) {
    use std::sync::OnceLock;
    static NEON: OnceLock<bool> = OnceLock::new();
    if *NEON.get_or_init(|| std::env::var("RR_NEON").map(|v| v == "1").unwrap_or(false)) { neon(ta, m, n, k, a, b, c, acc) } else { accelerate(ta, m, n, k, a, b, c, acc) }
}

const NR: usize = 16;
const MR: usize = 6;

/// 6x16 register-blocked kernel. B is packed into strips; A is read in place.
#[cfg(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
#[allow(clippy::too_many_arguments)]
pub fn neon(ta: bool, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32], acc: bool) {
    assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    if !acc { c[..m * n].fill(0.0); }
    const KC: usize = if cfg!(target_arch = "aarch64") { 640 } else { 384 };
    thread_local! { static PB: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(vec![]) }; }
    PB.with_borrow_mut(|pb| {
        let strips = n.div_ceil(NR);
        pb.resize(KC * NR * strips, 0.0);
        let mut p0 = 0;
        while p0 < k {
            let kc = (k - p0).min(KC);
            for j in 0..strips {
                let w = (n - j * NR).min(NR);
                for p in 0..kc {
                    let d = &mut pb[(j * kc + p) * NR..(j * kc + p + 1) * NR];
                    d[w..].fill(0.0);
                    d[..w].copy_from_slice(&b[(p0 + p) * n + j * NR..(p0 + p) * n + j * NR + w]);
                }
            }
            let mut i = 0;
            while i < m {
                let mr = (m - i).min(MR);
                for j in 0..strips {
                    let w = (n - j * NR).min(NR);
                    let strip = &pb[j * kc * NR..(j + 1) * kc * NR];
                    let mut r = [[0f32; NR]; MR];
                    // (start, step along k, step along rows)
                    let (s0, sk, sr) = if ta { (p0 * m + i, m, 1) } else { (i * k + p0, 1, k) };
                    unsafe { if mr == MR { micro::<MR>(kc, &a[s0..], sk, sr, strip, &mut r) } else { for q in 0..mr { micro::<1>(kc, &a[s0 + q * sr..], sk, sr, strip, (&mut r[q..q + 1]).try_into().unwrap()) } } }
                    for q in 0..mr { for (x, y) in c[(i + q) * n + j * NR..(i + q) * n + j * NR + w].iter_mut().zip(&r[q]) { *x += y; } }
                }
                i += mr;
            }
            p0 += kc;
        }
    })
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn micro<const M: usize>(kc: usize, a: &[f32], sk: usize, sr: usize, b: &[f32], out: &mut [[f32; NR]; M]) {
    use core::arch::aarch64::*;
    debug_assert!(a.len() > (kc - 1) * sk + (M - 1) * sr && b.len() >= kc * NR);
    let mut r = [[vdupq_n_f32(0.0); 4]; M];
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    for p in 0..kc {
        let q = pb.add(p * NR);
        let bv = [vld1q_f32(q), vld1q_f32(q.add(4)), vld1q_f32(q.add(8)), vld1q_f32(q.add(12))];
        for i in 0..M {
            let x = vld1q_dup_f32(pa.add(p * sk + i * sr));
            for v in 0..4 { r[i][v] = vfmaq_f32(r[i][v], x, bv[v]); }
        }
    }
    for i in 0..M { for v in 0..4 { vst1q_f32(out[i].as_mut_ptr().add(4 * v), r[i][v]); } }
}

/// The same kernel for AVX2: twelve running sums, so both multiply-add units stay busy.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
unsafe fn micro<const M: usize>(kc: usize, a: &[f32], sk: usize, sr: usize, b: &[f32], out: &mut [[f32; NR]; M]) {
    use core::arch::x86_64::*;
    debug_assert!(a.len() > (kc - 1) * sk + (M - 1) * sr && b.len() >= kc * NR);
    let mut r = [[_mm256_setzero_ps(); 2]; M];
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    for p in 0..kc {
        let q = pb.add(p * NR);
        let (b0, b1) = (_mm256_loadu_ps(q), _mm256_loadu_ps(q.add(8)));
        for i in 0..M {
            let x = _mm256_broadcast_ss(&*pa.add(p * sk + i * sr));
            r[i][0] = _mm256_fmadd_ps(x, b0, r[i][0]);
            r[i][1] = _mm256_fmadd_ps(x, b1, r[i][1]);
        }
    }
    for i in 0..M { for v in 0..2 { _mm256_storeu_ps(out[i].as_mut_ptr().add(8 * v), r[i][v]); } }
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub fn accelerate(ta: bool, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32], acc: bool) {
    assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    unsafe {
        cblas_sgemm(101, if ta { 112 } else { 111 }, 111, m as i32, n as i32, k as i32, 1.0, a.as_ptr(), if ta { m } else { k } as i32, b.as_ptr(), n as i32, if acc { 1.0 } else { 0.0 }, c.as_mut_ptr(), n as i32);
    }
}

/// Portable version: packed panels and a 4x8 register-blocked kernel, split over rows when threads exist.
#[cfg(not(target_os = "macos"))]
pub fn gemm(ta: bool, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32], acc: bool) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    if crate::pool::threads() == 1 { return neon(ta, m, n, k, a, b, c, acc); }
    assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    if !acc { c[..m * n].fill(0.0); }
    const KC: usize = 256;
    let nn = n.next_multiple_of(8);
    let mut pb = vec![0f32; KC * nn];
    let t = crate::pool::threads();
    // small products are not worth waking anyone for
    let parts = if m * n * k < 200_000 { 1 } else { (t * 2).min(m.div_ceil(4)) };
    let step = m.div_ceil(4).div_ceil(parts) * 4;
    struct Out(*mut f32);
    unsafe impl Sync for Out {}
    let out = Out(c.as_mut_ptr());
    let mut p0 = 0;
    while p0 < k {
        let kc = (k - p0).min(KC);
        // B in strips of 8 columns
        for j in (0..n).step_by(8) {
            let w = (n - j).min(8);
            for p in 0..kc {
                let d = &mut pb[j * kc + p * 8..j * kc + p * 8 + 8];
                d[w..].fill(0.0);
                d[..w].copy_from_slice(&b[(p0 + p) * n + j..(p0 + p) * n + j + w]);
            }
        }
        let (pb, out) = (&pb, &out);
        crate::pool::run(parts, &|part| {
            let mut pa = [0f32; KC * 4];
            let (lo, hi) = (part * step, ((part + 1) * step).min(m));
            if lo >= hi { return; }
            // each part owns its own rows of C
            let c = unsafe { std::slice::from_raw_parts_mut(out.0.add(lo * n), (hi - lo) * n) };
            for i in (lo..hi).step_by(4) {
                let mr = (hi - i).min(4);
                let mut any = false;
                for p in 0..kc { for q in 0..4 {
                    let v = if q < mr { if ta { a[(p0 + p) * m + i + q] } else { a[(i + q) * k + p0 + p] } } else { 0.0 };
                    any |= v != 0.0;
                    pa[p * 4 + q] = v;
                } }
                if !any { continue; }
                for j in (0..n).step_by(8) {
                    let w = (n - j).min(8);
                    let r = kernel(&pa[..kc * 4], &pb[j * kc..(j + 8) * kc]);
                    for q in 0..mr { for (x, y) in c[(i - lo + q) * n + j..(i - lo + q) * n + j + w].iter_mut().zip(&r[q]) { *x += y; } }
                }
            }
        });
        p0 += kc;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn kernel(a: &[f32], b: &[f32]) -> [[f32; 8]; 4] {
    use core::arch::wasm32::*;
    let kc = a.len() / 4;
    assert!(b.len() >= kc * 8);
    unsafe {
        let mut r = [f32x4_splat(0.0); 8];
        let (mut pa, mut pb) = (a.as_ptr(), b.as_ptr());
        for _ in 0..kc {
            let (b0, b1) = (v128_load(pb as *const v128), v128_load(pb.add(4) as *const v128));
            macro_rules! row { ($q:expr) => {{
                let x = v128_load32_splat(pa.add($q) as *const u32);
                r[2 * $q] = f32x4_add(r[2 * $q], f32x4_mul(x, b0));
                r[2 * $q + 1] = f32x4_add(r[2 * $q + 1], f32x4_mul(x, b1));
            }} }
            row!(0); row!(1); row!(2); row!(3);
            pa = pa.add(4);
            pb = pb.add(8);
        }
        core::mem::transmute(r)
    }
}

#[cfg(all(not(target_os = "macos"), not(all(target_arch = "wasm32", target_feature = "simd128"))))]
fn kernel(a: &[f32], b: &[f32]) -> [[f32; 8]; 4] {
    let mut r = [[0f32; 8]; 4];
    for (x, y) in a.chunks_exact(4).zip(b.chunks_exact(8)) { for q in 0..4 { for j in 0..8 { r[q][j] += x[q] * y[j]; } } }
    r
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    #[test]
    fn neon_matches_accelerate() {
        let mut g = crate::cards::Rng::new(2);
        for (ta, m, n, k) in [(false, 13, 33, 700), (true, 25, 16, 1300), (false, 1, 1, 1), (false, 170, 48, 169), (true, 7, 90, 5)] {
            let a: Vec<f32> = (0..m * k).map(|_| g.f() - 0.5).collect();
            let b: Vec<f32> = (0..n * k).map(|_| g.f() - 0.5).collect();
            let (mut x, mut y) = (vec![1f32; m * n], vec![1f32; m * n]);
            super::accelerate(ta, m, n, k, &a, &b, &mut x, true);
            super::neon(ta, m, n, k, &a, &b, &mut y, true);
            for (p, q) in x.iter().zip(&y) { assert!((p - q).abs() < 2e-3, "{p} {q}"); }
        }
    }
}
