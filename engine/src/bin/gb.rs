use engine::blas::gemm;
use std::time::Instant;
fn main() {
    let n = 1128;
    let a = vec![0.5f32; n * n];
    for k in [16usize, 32, 64] {
        let b = vec![0.3f32; n * k];
        let mut c = vec![0f32; n * k];
        let t = Instant::now();
        for _ in 0..50 { gemm(false, n, k, n, &a, &b, &mut c, false); }
        let s = t.elapsed().as_secs_f64() / 50.0;
        println!("eq gemm k={k}: {:.0} us, {:.0} GFLOPS", s * 1e6, 2.0 * (n * n * k) as f64 / s / 1e9);
        let p = vec![0.1f32; n * 256];
        let mut e = vec![0f32; 256 * k];
        let t = Instant::now();
        for _ in 0..50 { gemm(true, 256, k, n, &p, &b, &mut e, false); }
        println!("   pool T: {:.0} us", t.elapsed().as_secs_f64() / 50.0 * 1e6);
        let t = Instant::now();
        for _ in 0..50 { gemm(false, n, k, 256, &p, &e, &mut c, false); }
        println!("   out: {:.0} us", t.elapsed().as_secs_f64() / 50.0 * 1e6);
    }
}
