// Preflop: does asking the net only every few iterations change the strategy?  preevery <pre.rrn>
use engine::{net::*, solver::*, tree::*};
fn main() {
    let p = PreNet::load(&std::fs::read(std::env::args().nth(1).unwrap()).unwrap());
    let t = Tree::build(&Spec { pot: 0, stack: 20000, bets: [100, 50], first: 1, min_bet: 100, river: false, sizes: vec![vec![0.5, 0.75, 1.0], vec![1.0, 1.5], vec![0.7, 1.1], vec![0.8]], allin: true, history: vec![], max_raises: 5, guest: None, mid: None, narrow: None, shallow: f32::MAX });
    let (h, c) = (PreNet::hands169(), NetCtx::Preflop(&p));
    let u = p.to_classes(&vec![1.0 / 1326.0; 1326]);
    let go = |it: usize, ev: usize| { let mut s = Solver::new(&t, p.board(&h, &c), 20000, &u, &u); s.every = ev; let t0 = std::time::Instant::now(); s.run(Opts::n(it)); let d = t0.elapsed().as_secs_f64() * 1e3; s.eval_average(); let f = (0..5).map(|a| (0..169).map(|x| s.strat_at(0, a)[x] * u[x]).sum::<f32>()).collect::<Vec<_>>(); (s.cfv_at(1, 0).to_vec(), f, d) };
    let (a, f, _) = go(4000, 0);
    println!("reference opening mix (fold, limp, 2x, 2.5x, 3x): {f:.3?}, small blind wins {:.4} bb", a.iter().zip(&u).map(|(x, y)| x * y).sum::<f32>());
    for (it, ev) in [(150usize, 0usize), (150, 1), (150, 4), (250, 0), (250, 4), (500, 8), (1000, 4)] {
        let (b, f, d) = go(it, ev);
        println!("{it} iterations, every {ev}: {:.0} ms, value error {:.4} bb, mix {f:.3?}", d, a.iter().zip(&b).zip(&u).map(|((x, y), w)| (x - y).abs() * w).sum::<f32>());
    }
}
