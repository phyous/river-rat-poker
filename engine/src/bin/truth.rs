// End-of-turn nets against the exact answer: every river card solved to the end.
//   truth <states.bin> <count> <net.rrn> [net.rrn ...]     states: self-play turn_end shards
// RIVER=net.rrn also grades that river net averaged over all rivers: the best a student taught by it could do.
use engine::{cards::*, gen::*, net::*, solver::*, terminal::*};
use rayon::prelude::*;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (b, cnt) = (std::fs::read(&a[1]).unwrap(), a[2].parse::<usize>().unwrap());
    let nets: Vec<Net> = a[3..].iter().map(|p| Net::load(&std::fs::read(p).unwrap())).collect();
    let river = std::env::var("RIVER").ok().map(|p| Net::load(&std::fs::read(p).unwrap()));
    let n = 1128;
    let rec = 12 + 8 * n;
    let total = b.len() / rec;
    let r: Vec<Vec<f64>> = (0..cnt).into_par_iter().map(|k| {
        let x = &b[(k * (total / cnt)) * rec..][..rec];
        let h = Hands::new(&x[..4]);
        let spr = f32::from_le_bytes(x[8..12].try_into().unwrap());
        let mut rg = [0, 1].map(|p| (0..n).map(|i| from_f16(u16::from_le_bytes([x[12 + 2 * (p * n + i)], x[13 + 2 * (p * n + i)]]))).collect::<Vec<f32>>());
        for v in &mut rg { engine::ranges::normalise(v); }
        // truth: average counterfactual value over the 44 rivers each pair of hands allows
        let mut exact = [vec![0f32; n], vec![0f32; n]];
        let mut taught = [vec![0f32; n], vec![0f32; n]];
        for c in (0..52u8).filter(|c| !h.board.contains(c)) {
            let mut bd = h.board.clone();
            bd.push(c);
            let h5 = Hands::new(&bd);
            let sd = Showdown::new(&h5);
            let map: Vec<usize> = h5.idx.iter().map(|j| h.idx.binary_search(j).unwrap()).collect();
            let sub = [0, 1].map(|p| map.iter().map(|&j| rg[p][j]).collect::<Vec<f32>>());
            let sp = spec(spr, true);
            let t = engine::tree::Tree::build(&sp);
            let mut s = Solver::new(&t, Board { h: &h5, sd: Some(&sd), eq: None, mass: None, net: None }, sp.stack, &sub[0], &sub[1]);
            s.run(Opts::label(600));
            s.eval_average();
            if let Some(net) = &river {
                let m = h5.n;
                let e5 = equity_matrix(&h5);
                let (mut r5, mut o) = (vec![0f32; m * 16], vec![0f32; m * 16]);
                for i in 0..m { r5[i * 16] = sub[1][i]; r5[i * 16 + 1] = sub[0][i]; }
                NetCtx::Board(net.bind(&h5)).eval(&h5, &e5, &r5, &mut o, 16, &[1.0], &[spr], 0, &mut Default::default());
                for p in 0..2 { for (i, &j) in map.iter().enumerate() { taught[p][j] += o[i * 16 + p] / 44.0; } }
            }
            for p in 0..2 { for (i, &j) in map.iter().enumerate() { exact[p][j] += s.cfv_at(p, 0)[i] / 44.0; } }
        }
        let eq = equity_matrix(&h);
        let (mut inp, mut m) = (vec![0f32; n * 16], vec![0f32; n * 16]);
        for i in 0..n { inp[i * 16] = rg[1][i]; inp[i * 16 + 1] = rg[0][i]; }
        compat(&h, &inp, &mut m, 16);
        let err = |v: &dyn Fn(usize, usize) -> f32| (0..2).map(|p| { let (mut e, mut z) = (0f64, 0f64); for i in 0..n { let q = m[i * 16 + p]; if q > 1e-4 { e += (rg[p][i] * (v(p, i) - exact[p][i]).abs() / q) as f64; z += rg[p][i] as f64; } } e / z }).sum::<f64>() / 2.0;
        let mut out = vec![err(&|p, i| { let mut s = 0.0; for j in 0..n { s += eq[i * n + j] * rg[1 - p][j]; } 0.5 * s })]; // "check it down" baseline
        if river.is_some() { out.push(err(&|p, i| taught[p][i])); }
        for net in &nets {
            let mut o = vec![0f32; n * 16];
            NetCtx::Board(net.bind(&h)).eval(&h, &eq, &inp, &mut o, 16, &[1.0], &[spr], 0, &mut Default::default());
            out.push(err(&|p, i| o[i * 16 + p]));
        }
        out
    }).collect();
    let nm: Vec<&str> = std::iter::once("all-in equity only").chain(river.iter().map(|_| "river net averaged over every card (the teacher)")).chain(a[3..].iter().map(|s| s.as_str())).collect();
    for (j, s) in nm.iter().enumerate() { let m = r.iter().map(|x| x[j]).sum::<f64>() / cnt as f64; println!("{s}: {m:.5} pots of error over {cnt} self-play situations"); }
}
