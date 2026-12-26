// How many CFR iterations do training targets need? Compare values with a long solve.
use engine::{cards::*, gen::*, solver::*, terminal::*};
use rayon::prelude::*;
fn main() {
    let mut var: Vec<(String, Opts)> = vec![];
    let i = 120usize;
    for (n, alt, pred, al, g, sk) in [
        ("simultaneous updates, a=3 g=1", false, false, 3.0f32, 1.0f32, i / 4),
        ("alternating updates", true, false, 3.0, 1.0, i / 4),
        ("predictive regret matching", true, true, 3.0, 1.0, i / 4),
        ("average weight g=2", true, false, 3.0, 2.0, i / 4),
        ("regret discount a=1.5", true, false, 1.5, 2.0, i / 4),
        ("predictive again, at a=1.5", true, true, 1.5, 2.0, i / 4),
        ("regret discount a=1", true, false, 1.0, 2.0, i / 4),
        ("regret discount a=2", true, false, 2.0, 2.0, i / 4),
        ("average weight g=4", true, false, 1.5, 4.0, i / 4),
        ("no warm-up skip", true, false, 1.5, 4.0, 0),
        ("skip half", true, false, 1.5, 4.0, i / 2),
        ("average weight g=8", true, false, 1.5, 8.0, i / 4),
    ] { var.push((n.to_string(), Opts { iters: i, alpha: al, skip: sk, alt, pred, gamma: g, rise: 0.0 })); }
    let e: Vec<Vec<(f64, f64, f64)>> = (0..112u64).into_par_iter().map(|s| {
        let mut r = Rng::new(s + 99);
        let h = Hands::new(&r.deal(5, &[]));
        let sd = Showdown::new(&h);
        let a = river_spot(&mut r, &h, &sd, 3000);
        var.iter().map(|(_, o)| {
            let t0 = std::time::Instant::now();
            let b = solve_river(&h, &sd, a.spr, a.r.clone(), *o);
            let dt = t0.elapsed().as_secs_f64();
            let (mut u, mut w) = (0f64, 0f64);
            for p in 0..2 { for x in 0..h.n { let d = (a.v[p][x] - b.v[p][x]) as f64; u += d.abs() / h.n as f64 / 2.0; w += d.abs() * a.r[p][x] as f64 / 2.0; } }
            (u, w, dt)
        }).collect()
    }).collect();
    let n = e.len() as f64;
    for (j, v) in var.iter().enumerate() {
        let m = |f: fn(&(f64, f64, f64)) -> f64| e.iter().map(|x| f(&x[j])).sum::<f64>() / n;
        println!("{:34} uniform {:.4}  range-weighted {:.4}  {:.1} ms", v.0, m(|x| x.0), m(|x| x.1), 1e3 * m(|x| x.2));
    }
}
