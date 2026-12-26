// Solve the 6-seat preflop tree: pre6 <pre.rrn> <out.bin> <iters> [depth in big blinds, default 200]
use engine::{net::PreNet, pre6::{solve::Cfr, *}};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let net = PreNet::load(&std::fs::read(&a[1]).unwrap());
    let t = Tree::build(a.get(4).map(|x| x.parse().unwrap()).unwrap_or(200.0));
    println!("{} nodes, {} decisions", t.nodes.len(), t.nodes.iter().filter(|n| n.kind == K::Act).count());
    let mut s = Cfr::new(&t, &net);
    let t0 = std::time::Instant::now();
    let it: usize = a[3].parse().unwrap();
    s.run(it, |i, ev| if i % (it / 10).max(1) == 0 { println!("iter {i} {:.0}s  bb/hand by seat {:?} total {:.4}", t0.elapsed().as_secs_f64(), ev.map(|x| (x * 1000.0).round() / 1000.0), ev.iter().sum::<f32>()); });
    s.finish();
    let ev = s.evs();
    println!("average strategy: bb/hand {:?}, total {:.4}", ev.map(|x| (x * 1000.0).round() / 1000.0), ev.iter().sum::<f32>());
    let names = ["UTG", "HJ", "CO", "BTN", "SB", "BB"];
    let mut id = 0;
    for p in 0..5 {
        let nd = &t.nodes[id];
        let fr = |j: usize| s.reach_at(nd.first as usize + j, p).iter().sum::<f32>() * 100.0;
        println!("folded to {}: raise {:.1}%  call {:.1}%", names[p], fr(2), fr(1));
        id = t.child(id, b'f').unwrap();
    }
    for eps in [0.01f32, 0.03] { println!("table with eps {eps}: {:.1} MB", s.export(eps).len() as f64 / 1e6); }
    std::fs::write(&a[2], s.export(0.02)).unwrap();
}
