// Solve throughput: tput <net> <spots> <iters>, threads from RAYON_NUM_THREADS
use engine::{cards::*, gen::*, net::*, ranges::*, solver::*, terminal::*};
use rayon::prelude::*;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let net = Net::load(&std::fs::read(&a[1]).unwrap());
    let (n, it): (u64, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let t0 = std::time::Instant::now();
    (0..n).into_par_iter().for_each(|i| {
        let mut r = Rng::new(i);
        let h = Hands::new(&r.deal(4, &[]));
        let eq = equity_matrix(&h);
        let ctx = NetCtx::Board(net.bind(&h));
        let o = strength_order(&h);
        let rg = [random_range(&mut r, &h, &o), random_range(&mut r, &h, &o)];
        solve_net(&h, &eq, &ctx, random_spr(&mut r), rg, Opts::n(it));
    });
    println!("threads {} : {:.1} solves/s", rayon::current_num_threads(), n as f64 / t0.elapsed().as_secs_f64());
}
