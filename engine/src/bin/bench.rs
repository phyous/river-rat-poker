use engine::{cards::*, solver::*, terminal::*, tree::*};
use std::time::Instant;
fn main() {
    let mut g = Rng::new(7);
    for &(spr, ref sizes) in &[(1.0f32, vec![vec![0.33, 0.75, 1.5], vec![0.5, 1.0], vec![1.0]]), (5.0, vec![vec![0.33, 0.75, 1.5], vec![0.5, 1.0], vec![1.0]]), (30.0, vec![vec![0.33, 0.75, 1.5], vec![0.5, 1.0], vec![1.0]])] {
        let h = Hands::new(&g.deal(5, &[]));
        let sd = Showdown::new(&h);
        let pot = 10000;
        let t = Tree::build(&Spec { pot, stack: (spr * pot as f32) as i32, bets: [0, 0], first: 0, min_bet: 100, river: true, sizes: sizes.clone(), allin: true, history: vec![], max_raises: 4, guest: None, mid: None, narrow: None, shallow: f32::MAX });
        let r: Vec<Vec<f32>> = (0..2).map(|_| (0..h.n).map(|_| g.f() / 540.0).collect()).collect();
        println!("spr {spr} nodes {} slots {}", t.nodes.len(), t.slots);
        for alpha in [3.0f32] { for it in [100, 250] {
            let mut s = Solver::new(&t, Board { h: &h, sd: Some(&sd), eq: None, mass: None, net: None }, (spr * pot as f32) as i32, &r[0], &r[1]);
            let t0 = Instant::now();
            s.run(Opts { alpha, ..Opts::n(it) });
            let dt = t0.elapsed();
            s.eval_average();
            let zs: f32 = (0..2).map(|p| s.cfv_at(p, 0).iter().zip(&r[p]).map(|(a, b)| a * b).sum::<f32>()).sum();
            println!("  a={alpha} iters {it}: {:.1} ms ({:.0} us/it)  expl {:.3}% pot  zero-sum {zs:.1e}", dt.as_secs_f64() * 1e3, dt.as_secs_f64() * 1e6 / it as f64, 100.0 * s.exploitability());
        } }
    }
    for nb in [3, 4] {
        let h = Hands::new(&g.deal(nb, &[]));
        let t0 = Instant::now();
        let m = equity_matrix(&h);
        println!("equity matrix {nb} cards {:.1} ms ({})", t0.elapsed().as_secs_f64() * 1e3, m.len());
    }
}
