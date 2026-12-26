// Matrix kernel: right answers, and how fast.
use engine::blas::gemm;
fn main() {
    let mut x = 1u32;
    let mut f = || { x = x.wrapping_mul(1664525).wrapping_add(1013904223); (x >> 8) as f32 / 8388608.0 - 1.0 };
    let mut worst = 0f32;
    for (ta, m, n, k) in [(false, 7, 16, 5), (true, 13, 48, 1128), (false, 1128, 64, 1128), (false, 1127, 40, 129), (true, 128, 32, 1081), (false, 1, 1, 1), (false, 6, 17, 385)] {
        let a: Vec<f32> = (0..m * k).map(|_| f()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| f()).collect();
        let mut c = vec![0f32; m * n];
        gemm(ta, m, n, k, &a, &b, &mut c, false);
        for i in (0..m).step_by(m.div_ceil(9)) { for j in 0..n { let s: f64 = (0..k).map(|p| a[if ta { p * m + i } else { i * k + p }] as f64 * b[p * n + j] as f64).sum(); worst = worst.max((s as f32 - c[i * n + j]).abs()); } }
    }
    let (m, n, k) = (1128, 64, 1128);
    let (a, b): (Vec<f32>, Vec<f32>) = ((0..m * k).map(|_| f()).collect(), (0..k * n).map(|_| f()).collect());
    let mut c = vec![0f32; m * n];
    let t = std::time::Instant::now();
    for _ in 0..60 { gemm(false, m, n, k, &a, &b, &mut c, false); }
    println!("largest error {worst:.1e}; {:.1} billion multiply-adds a second on one thread", 60.0 * (m * n * k) as f64 / t.elapsed().as_secs_f64() / 1e9);
}
