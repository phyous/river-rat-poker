// The column cache must not change results: solve the same turn spot with and without it.
use engine::{cards::*, gen::*, net::*, ranges::*, solver::*, terminal::*, tree::*};
fn main() {
    let net = Net::load(&std::fs::read(std::env::args().nth(1).unwrap()).unwrap());
    let mut r = Rng::new(5);
    let h = Hands::new(&r.deal(4, &[]));
    let eq = equity_matrix(&h);
    let ctx = NetCtx::Board(net.bind(&h));
    let o = strength_order(&h);
    let (a, b) = (random_range(&mut r, &h, &o), random_range(&mut r, &h, &o));
    let sp = spec(3.0, false);
    let t = Tree::build(&sp);
    let mut v = vec![];
    for alt in [true, false] {
        let t0 = std::time::Instant::now();
        let mut s = Solver::new(&t, Board { h: &h, sd: None, eq: Some(&eq), mass: None, net: Some(&ctx) }, sp.stack, &a, &b);
        s.no_cache = !alt;
        s.run(Opts::n(200));
        s.eval_average();
        println!("cache {alt}: {:.0} ms, {} nodes, exploitability {:.3}% pot (leaf values held fixed)", t0.elapsed().as_secs_f64() * 1e3, t.nodes.len(), 100.0 * s.exploitability());
        v.push(s.cfv_at(0, 0).to_vec());
    }
    println!("max |diff| {:.2e}", v[0].iter().zip(&v[1]).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max));
}
