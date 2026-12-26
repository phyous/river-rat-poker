// How exploitable is turn play that trusts a value net?  Solve the turn with the net, then replace every
// street-end value with the truth (all 48 rivers solved exactly) and see how much each side could gain by
// changing its turn play.   turnexam <states.bin (self-play "turn" shards)> <count> <net.rrn> [...]
use engine::{cards::*, gen::*, net::*, solver::*, terminal::*, tree::*};
use rayon::prelude::*;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (b, cnt) = (std::fs::read(&a[1]).unwrap(), a[2].parse::<usize>().unwrap());
    let nets: Vec<Net> = a[3..].iter().map(|p| Net::load(&std::fs::read(p).unwrap())).collect();
    let n = 1128;
    let rec = 12 + 8 * n;
    let total = b.len() / rec;
    let whr: std::sync::Mutex<std::collections::HashMap<usize, [[f64; 4]; 7]>> = Default::default();
    let r: Vec<Vec<[f64; 3]>> = (0..cnt).into_par_iter().map(|k| {
        let x = &b[(k * (total / cnt)) * rec..][..rec];
        let h = Hands::new(&x[..4]);
        let spr = f32::from_le_bytes(x[8..12].try_into().unwrap());
        let mut rg = [0, 1].map(|p| (0..n).map(|i| from_f16(u16::from_le_bytes([x[12 + 2 * (p * n + i)], x[13 + 2 * (p * n + i)]]))).collect::<Vec<f32>>());
        for v in &mut rg { engine::ranges::normalise(v); }
        let eq = equity_matrix(&h);
        let sp = spec(spr, false);
        let t = Tree::build(&sp);
        nets.iter().map(|net| {
            let ctx = NetCtx::Board(net.bind(&h));
            let mut s = Solver::new(&t, Board { h: &h, sd: None, eq: Some(&eq), mass: None, net: Some(&ctx) }, sp.stack, &rg[0], &rg[1]);
            let ev = |k: &str, d: f32| std::env::var(k).map(|v| v.parse().unwrap()).unwrap_or(d);
            s.every = ev("EVERY", 2.0) as usize;
            let it = ev("ITERS", 400.0) as usize;
            s.run(Opts { alpha: ev("ALPHA", 1.5), gamma: ev("GAMMA", 4.0), skip: (it as f32 * ev("SKIP", 0.25)) as usize, rise: ev("RISE", 0.0), ..Opts::n(it) });
            s.eval_average();
            let believed = s.exploitability() as f64;
            let v0: f32 = s.cfv_at(0, 0).iter().zip(&rg[0]).map(|(a, b)| a * b).sum();
            // the truth at every leaf
            let before = s.cfv.clone();
            for (i, nd) in t.nodes.iter().enumerate() {
                let Kind::Leaf { pot } = nd.kind else { continue };
                let rr = [s.reach_at(0, i).to_vec(), s.reach_at(1, i).to_vec()];
                let z = [rr[0].iter().sum::<f32>(), rr[1].iter().sum::<f32>()];
                let mut v = [vec![0f32; n], vec![0f32; n]];
                if z[0] * z[1] > 1e-7 && std::env::var("QUICK").is_err() {
                    for c in (0..52u8).filter(|c| !h.board.contains(c)) {
                        let mut bd = h.board.clone();
                        bd.push(c);
                        let h5 = Hands::new(&bd);
                        let sd = Showdown::new(&h5);
                        let map: Vec<usize> = h5.idx.iter().map(|j| h.idx.binary_search(j).unwrap()).collect();
                        let sub = [0, 1].map(|p| map.iter().map(|&j| rr[p][j] / z[p]).collect::<Vec<f32>>());
                        let rs = spec((sp.stack - nd.bets[0]) as f32 / pot, true);
                        let rt = Tree::build(&rs);
                        let mut q = Solver::new(&rt, Board { h: &h5, sd: Some(&sd), eq: None, mass: None, net: None }, rs.stack, &sub[0], &sub[1]);
                        q.run(if ev("RITERS", 500.0) == 150.0 { Opts::n(150) } else { Opts::label(ev("RITERS", 500.0) as usize) });
                        q.eval_average();
                        for p in 0..2 { for (m, &j) in map.iter().enumerate() { v[p][j] += q.cfv_at(p, 0)[m] / 44.0 * z[1 - p] * pot / t.pot; } }
                    }
                }
                for p in 0..2 { s.cfv[p][i * n..(i + 1) * n].copy_from_slice(&v[p]); }
            }
            // where the net's mistakes sit: value error felt by each player (weighted by the hands it could bring), by how often it takes that line itself
            if std::env::var("WHERE").is_ok() { let mut w = whr.lock().unwrap(); let w = w.entry(net as *const _ as usize).or_insert([[0f64; 4]; 7]);
                for (i, nd) in t.nodes.iter().enumerate() { let Kind::Leaf { pot } = nd.kind else { continue }; for p in 0..2 {
                    let (own, opp) = (s.reach_at(p, i).iter().sum::<f32>(), s.reach_at(1 - p, i).iter().sum::<f32>());
                    let e: f32 = (0..n).map(|h| rg[p][h] * (s.cfv[p][i * n + h] - before[p][i * n + h]).abs()).sum();
                    let own_e: f32 = (0..n).map(|h| s.reach_at(p, i)[h] * (s.cfv[p][i * n + h] - before[p][i * n + h]).abs()).sum();
                    let b = [1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5].iter().filter(|&&x| own > x).count(); let sc = (opp * pot / t.pot).max(1e-9);
                    w[b][0] += 1.0; w[b][1] += e as f64; w[b][2] += (e / sc) as f64; w[b][3] += (own_e / sc / own.max(1e-12)) as f64; } } }
            s.propagate();
            let v1: f32 = s.cfv_at(0, 0).iter().zip(&rg[0]).map(|(a, b)| a * b).sum();
            [believed, s.exploitability() as f64, (v1 - v0).abs() as f64]
        }).collect()
    }).collect();
    for (j, nm) in a[3..].iter().enumerate() { if let Some(w) = whr.lock().unwrap().get(&(&nets[j] as *const _ as usize)) {
        println!("{nm}: own reach | leaves a spot | error felt, % of pot a spot | error per hand brought, leaf pots | per hand really there");
        for (b, x) in w.iter().enumerate() { if x[0] > 0.0 { println!("  {:>7} | {:5.1} | {:6.2} | {:.4} | {:.4}", ["<.0001", "<.001", "<.01", "<.05", "<.2", "<.5", ">.5"][b], x[0] / cnt as f64, 100.0 * x[1] / cnt as f64, x[2] / x[0], x[3] / x[0]); } }
    } }
    // OUT=file: one line per net and spot, so nets can be compared on identical hands
    if let Ok(p) = std::env::var("OUT") {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(p).unwrap();
        for (j, nm) in a[3..].iter().enumerate() { for (k, x) in r.iter().enumerate() {
            let q = &b[(k * (total / cnt)) * rec..][..rec];
            writeln!(f, "{{\"net\": \"{nm}\", \"set\": \"{}\", \"n\": {cnt}, \"k\": {k}, \"spr\": {:.2}, \"believed\": {:.5}, \"really\": {:.5}}}", a[1], f32::from_le_bytes(q[8..12].try_into().unwrap()), x[j][0], x[j][1]).unwrap();
        } }
    }
    for (j, nm) in a[3..].iter().enumerate() {
        let m = |q: usize| r.iter().map(|x| x[j][q]).sum::<f64>() / cnt as f64;
        println!("{nm}: thinks it can lose {:.2}% of the pot, really {:.2}% (both sides together); value of the spot off by {:.2}% on average, {cnt} spots", 100.0 * m(0), 100.0 * m(1), 100.0 * m(2));
    }
}
