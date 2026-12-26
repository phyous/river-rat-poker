// Does the solver need the value net on every iteration?  every <net.rrn>
use engine::{cards::*, gen::*, net::*, ranges::*, solver::*, terminal::*, tree::*};
use rayon::prelude::*;
fn main() {
    let net = Net::load(&std::fs::read(std::env::args().nth(1).unwrap()).unwrap());
    let var = [(120usize, 0usize), (120, 1), (120, 2), (120, 3), (120, 5), (240, 2), (240, 4), (60, 0)];
    let r: Vec<Vec<(f64, f64)>> = (0..32u64).into_par_iter().map(|i| {
        let mut r = Rng::new(i + 500);
        let h = Hands::new(&r.deal(4, &[]));
        let eq = equity_matrix(&h);
        let ctx = NetCtx::Board(net.bind(&h));
        let o = strength_order(&h);
        let rg = [random_range(&mut r, &h, &o), random_range(&mut r, &h, &o)];
        let sp = spec(random_spr(&mut r), false);
        let t = Tree::build(&sp);
        let go = |it: usize, ev: usize| {
            let t0 = std::time::Instant::now();
            let mut s = Solver::new(&t, Board { h: &h, sd: None, eq: Some(&eq), mass: None, net: Some(&ctx) }, sp.stack, &rg[0], &rg[1]);
            s.every = ev;
            s.run(Opts::n(it));
            let dt = t0.elapsed().as_secs_f64();
            s.eval_average();
            ([evs(&h, s.cfv_at(0, 0), &rg[1]), evs(&h, s.cfv_at(1, 0), &rg[0])], dt)
        };
        let (a, _) = go(1500, 0);
        var.iter().map(|&(it, ev)| { let (b, dt) = go(it, ev); ((0..2).map(|p| (0..h.n).map(|x| ((a[p][x] - b[p][x]).abs() * rg[p][x]) as f64).sum::<f64>()).sum::<f64>() / 2.0, dt) }).collect()
    }).collect();
    for (j, v) in var.iter().enumerate() {
        let m = |f: fn(&(f64, f64)) -> f64| r.iter().map(|x| f(&x[j])).sum::<f64>() / r.len() as f64;
        println!("{} iterations, net {}: error {:.5} pots, {:.0} ms", v.0, if v.1 == 0 { "twice each".into() } else { format!("every {}", v.1) }, m(|x| x.0), 1e3 * m(|x| x.1));
    }
}
