// gen river|turn|flop <out-prefix> <samples> <iters> <seed> [net.rrn]
use engine::{cards::*, feat::canonical, gen::*, net::*, ranges::*, solver::*, terminal::*};
use rayon::prelude::*;
use std::io::Write;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (out, n, iters, seed): (&str, usize, usize, u64) = (&a[2], a[3].parse().unwrap(), a[4].parse().unwrap(), a[5].parse().unwrap());
    if a[1] == "exact" { return exact_mode(&a[2], n, iters, seed); }
    if a[1] == "self" { return self_mode(&a[2], n, iters, seed, &a[6]); }
    let nb = match a[1].as_str() { "river" => 5, "turn" => 4, "flop" => 3, _ => panic!() };
    let net = a.get(6).map(|p| Net::load(&std::fs::read(p).unwrap()));
    let (shard, per_board) = (20000usize, if nb == 3 { 8 } else { 4 });
    let t0 = std::time::Instant::now();
    let mut made = 0;
    for s in 0..n.div_ceil(shard) {
        let f = format!("{out}_{seed}_{s:04}.bin");
        if std::path::Path::new(&f).exists() { continue; }
        let v: Vec<Vec<u8>> = (0..shard / per_board).into_par_iter().map(|i| {
            let mut r = Rng::new(seed.wrapping_mul(1_000_003).wrapping_add((s * shard + i) as u64));
            let mut bd = r.deal(nb, &[]);
            if nb == 3 { canonical(&mut bd); } // 1,755 distinct flops, so training can cache them
            let h = Hands::new(&bd);
            let mut b = vec![];
            if nb == 5 {
                let sd = Showdown::new(&h);
                for _ in 0..per_board { river_spot(&mut r, &h, &sd, iters).write(&mut b); }
            } else {
                let eq = equity_matrix(&h);
                let ctx = NetCtx::Board(net.as_ref().expect("needs a net").bind(&h));
                let ord = strength_order(&h);
                for _ in 0..per_board {
                    let spr = random_spr(&mut r);
                    let rg = [random_range(&mut r, &h, &ord), random_range(&mut r, &h, &ord)];
                    solve_net(&h, &eq, &ctx, spr, rg, Opts::n(iters)).write(&mut b);
                }
            }
            b
        }).collect();
        let tmp = format!("{f}.tmp");
        let mut w = std::io::BufWriter::new(std::fs::File::create(&tmp).unwrap());
        for x in v { w.write_all(&x).unwrap(); }
        drop(w);
        std::fs::rename(&tmp, &f).unwrap();
        made += shard;
        println!("{} samples, {:.0}/s", (s + 1) * shard, made as f64 / t0.elapsed().as_secs_f64());
    }
}

/// gen self <out-dir> <flops> <iters> <seed> <nets-dir>: writes <out-dir>/{flop,turn,river,flop_end,turn_end,pre_end}/s_*.bin
fn self_mode(out: &str, n: usize, iters: usize, seed: u64, dir: &str) {
    let rd = |n: &str| std::fs::read(format!("{dir}/{n}.rrn")).unwrap();
    let (pre, flop, turn) = (PreNet::load(&rd("pre")), Net::load(&rd("flop")), Net::load(&rd("turn")));
    let names = ["flop", "turn", "river", "flop_end", "turn_end", "pre_end"];
    for d in names { std::fs::create_dir_all(format!("{out}/{d}")).unwrap(); }
    let t0 = std::time::Instant::now();
    let chunk = 280;
    let mut cnt = [0usize; 6];
    for c in 0..n.div_ceil(chunk) {
        let f = |d: &str| format!("{out}/{d}/s_{seed}_{c:05}.bin");
        if std::path::Path::new(&f("pre_end")).exists() { continue; }
        let v: Vec<SelfOut> = (0..chunk).into_par_iter().map(|i| self_play(&mut Rng::new(seed.wrapping_mul(7_368_787).wrapping_add((c * chunk + i) as u64)), &pre, &flop, &turn, iters, 2, 2)).collect();
        for (k, d) in names.iter().enumerate() {
            let tmp = f(d) + ".tmp";
            let mut w = std::io::BufWriter::new(std::fs::File::create(&tmp).unwrap());
            for o in &v {
                let l = [&o.flop, &o.turn, &o.river, &o.flop_end, &o.turn_end, &o.pre_end][k];
                for s in l { s.write(&mut w); }
                cnt[k] += l.len();
            }
            drop(w);
            std::fs::rename(&tmp, f(d)).unwrap();
        }
        println!("{:?} {:?} in {:.0}s", names, cnt, t0.elapsed().as_secs_f64());
    }
}

/// End-of-turn situations with exact values: all 48 river cards solved. Ten of those river solutions per
/// situation are kept as river training spots (in <out-dir>_river), so nothing realistic is wasted.
///   gen exact <in-dir>,<out-dir> <part> <iters> <parts>     (parts lets several machines share the files)
fn exact_mode(dirs: &str, part: usize, iters: usize, parts: u64) {
    let (ind, out) = dirs.split_once(',').unwrap();
    // RIVERS_ONLY=1: just the ten river spots per situation, about five times faster
    let only = std::env::var("RIVERS_ONLY").is_ok();
    // FAST=1: coarse-to-fine solver, about 2.3 times quicker for the same error.  KEEP=n: how many rivers per situation (default 10)
    let fast = std::env::var("FAST").is_ok();
    let nk: usize = std::env::var("KEEP").map(|v| v.parse().unwrap()).unwrap_or(10);
    let rout = format!("{out}_river");
    for d in [out, rout.as_str()] { std::fs::create_dir_all(d).unwrap(); }
    let mut files: Vec<_> = std::fs::read_dir(ind).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).filter(|f| f.ends_with(".bin")).collect();
    files.sort();
    let (n, t0) = (1128usize, std::time::Instant::now());
    let rec = 12 + 8 * n;
    let mut made = 0;
    for (fi, f) in files.iter().enumerate().filter(|(i, _)| *i as u64 % parts == part as u64) {
        let dst = format!("{out}/{f}");
        if std::path::Path::new(&if only { format!("{rout}/{f}") } else { dst.clone() }).exists() { continue; }
        let b = std::fs::read(format!("{ind}/{f}")).unwrap();
        // four situations share each board, on the turn and on every river
        let v: Vec<(Vec<u8>, Vec<u8>)> = b.par_chunks_exact(4 * rec).enumerate().map(|(gi, g)| {
            let mut rng = Rng::new((fi * 1_000_003 + gi) as u64);
            let h = Hands::new(&g[..4]);
            let st: Vec<(f32, [Vec<f32>; 2])> = g.chunks_exact(rec).map(|x| {
                let mut rg = [0, 1].map(|p| (0..n).map(|i| from_f16(u16::from_le_bytes([x[12 + 2 * (p * n + i)], x[13 + 2 * (p * n + i)]]))).collect::<Vec<f32>>());
                for r in &mut rg { normalise(r); }
                (f32::from_le_bytes(x[8..12].try_into().unwrap()), rg)
            }).collect();
            let mut cfv: Vec<[Vec<f32>; 2]> = (0..4).map(|_| [vec![0f32; n], vec![0f32; n]]).collect();
            let keep = rng.deal(nk, &h.board);
            let mut river = vec![];
            for c in (0..52u8).filter(|c| !h.board.contains(c) && (!only || keep.contains(c))) {
                let mut bd = h.board.clone();
                bd.push(c);
                let h5 = Hands::new(&bd);
                let sd = Showdown::new(&h5);
                let map: Vec<usize> = h5.idx.iter().map(|j| h.idx.binary_search(j).unwrap()).collect();
                for (k, (spr, rg)) in st.iter().enumerate() {
                    let sub = [0, 1].map(|p| map.iter().map(|&j| rg[p][j]).collect::<Vec<f32>>());
                    let sp = spec(*spr, true);
                    let t = engine::tree::Tree::build(&sp);
                    let mut s = if fast { engine::coarse::solve_river_fast(&t, &h5, &sd, sp.stack, &sub[0], &sub[1], engine::coarse::Plan { coarse: 200, fine: iters, age: iters, keep: 1.0, cut: 1 }) } else {
                        let mut s = Solver::new(&t, Board { h: &h5, sd: Some(&sd), eq: None, mass: None, net: None }, sp.stack, &sub[0], &sub[1]);
                        s.run(Opts::label(iters));
                        s.eval_average();
                        s
                    };
                    for p in 0..2 { for (i, &j) in map.iter().enumerate() { cfv[k][p][j] += s.cfv_at(p, 0)[i] / 44.0; } }
                    if keep.contains(&c) {
                        let v = [evs(&h5, s.cfv_at(0, 0), &sub[1]), evs(&h5, s.cfv_at(1, 0), &sub[0])];
                        drop(s);
                        Sample { board: bd.clone(), spr: *spr, r: sub, v }.write(&mut river);
                    }
                }
            }
            let mut o = vec![];
            for ((spr, rg), c) in st.into_iter().zip(&cfv) {
                let v = [evs(&h, &c[0], &rg[1]), evs(&h, &c[1], &rg[0])];
                Sample { board: h.board.clone(), spr, r: rg, v }.write(&mut o);
            }
            (o, river)
        }).collect();
        std::fs::write(format!("{rout}/{f}"), v.iter().flat_map(|x| x.1.clone()).collect::<Vec<u8>>()).unwrap();
        if only { made += 4 * v.len(); println!("{made} situations, {:.0} river spots a second", made as f64 * nk as f64 / t0.elapsed().as_secs_f64()); continue; }
        std::fs::write(format!("{dst}.tmp"), v.iter().flat_map(|x| x.0.clone()).collect::<Vec<u8>>()).unwrap();
        std::fs::rename(format!("{dst}.tmp"), &dst).unwrap();
        made += 4 * v.len();
        println!("{made} exact situations, {:.1}/s", made as f64 / t0.elapsed().as_secs_f64());
    }
}
