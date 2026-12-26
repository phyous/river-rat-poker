// Flop exam. Solve the flop exactly as the live bot does (live menu, 800 iterations, end-of-flop net), then replace street-end values by
//  A: the start-of-turn net averaged exactly over all 49 turn cards (what the end-of-flop net was taught)
//  B: A plus (real turn solves - start-of-turn net) on CARDS sampled turn cards at the LEAVES most important leaves
// flopexam <states.bin> <first> <count> <stride> <end-of-flop net> <start-of-turn net> <end-of-turn net>
use engine::{bot::Cfg, cards::*, gen::*, net::*, solver::*, terminal::*, tree::*};
use rayon::prelude::*;
type V = [Vec<f32>; 2];
fn env(k: &str, d: usize) -> usize { std::env::var(k).map(|v| v.parse().unwrap()).unwrap_or(d) }
/// (best response value - strategy value) for both players: the reply is chosen looking at `sel` and scored with `val`
fn gain(t: &Tree, s: &Solver, n: usize, sel: &V, val: &V, z: f32) -> [f32; 2] {
    let mut out = [0f32; 2];
    for p in 0..2 {
        let (mut a, mut b, mut c) = (sel[p].clone(), val[p].clone(), val[p].clone());
        for i in (0..t.nodes.len()).rev() { if let Kind::Act { player, first, n: na, .. } = t.nodes[i].kind {
            let (f, na) = (first as usize, na as usize);
            for h in 0..n {
                if player as usize == p {
                    let mut k = 0; let mut q = 0.0; for x in 0..na { if a[(f + x) * n + h] > a[(f + k) * n + h] { k = x; } q += s.strat_at(i, x)[h] * c[(f + x) * n + h]; }
                    let (u, w) = (a[(f + k) * n + h], b[(f + k) * n + h]); a[i * n + h] = u; b[i * n + h] = w; c[i * n + h] = q;
                } else { let (mut u, mut w, mut q) = (0.0, 0.0, 0.0); for x in 0..na { u += a[(f + x) * n + h]; w += b[(f + x) * n + h]; q += c[(f + x) * n + h]; } a[i * n + h] = u; b[i * n + h] = w; c[i * n + h] = q; }
            }
        } }
        let r = s.reach_at(p, 0); out[p] = (0..n).map(|h| r[h] * (b[h] - c[h])).sum::<f32>() / z;
    }
    out
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let b = std::fs::read(&a[1]).unwrap(); let (lo, cnt, stride): (usize, usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap(), a[4].parse().unwrap());
    let ld = |p: &String| Net::load(&std::fs::read(p).unwrap()); let (ef, st, et) = (ld(&a[5]), ld(&a[6]), ld(&a[7]));
    let (n, rec) = (1176usize, 12 + 8 * 1176); let (ncards, nleaves, titers) = (env("CARDS", 0), env("LEAVES", 12), env("TITERS", 200));
    let r: Vec<String> = (0..cnt).into_par_iter().map(|q| {
        let id = lo + q * stride; let x = &b[id * rec..][..rec]; let h = Hands::new(&x[..3]); let spr = f32::from_le_bytes(x[8..12].try_into().unwrap());
        let mut rg = [0, 1].map(|p| (0..n).map(|i| from_f16(u16::from_le_bytes([x[12 + 2 * (p * n + i)], x[13 + 2 * (p * n + i)]]))).collect::<Vec<f32>>()); for v in &mut rg { engine::ranges::normalise(v); }
        let eq = equity_matrix(&h); let cfg = Cfg::default(); let pot = 100_000; let stack = (spr * pot as f32) as i32; let bb = 100_000.0 / (20000.0 / (spr + 0.5) / 100.0);
        let sp = Spec { pot, stack, bets: [0, 0], first: 0, min_bet: bb as i32, river: false, sizes: cfg.sizes[1].clone(), allin: true, history: vec![], max_raises: cfg.max_raises[1], guest: None, mid: None, narrow: None, shallow: f32::MAX };
        let t = Tree::build(&sp); let ctx = NetCtx::Board(ef.bind(&h));
        let mut s = Solver::new(&t, Board { h: &h, sd: None, eq: Some(&eq), mass: None, net: Some(&ctx) }, sp.stack, &rg[0], &rg[1]); s.every = 1; s.run(Opts::n(env("ITERS", 800))); s.eval_average();
        let (mut i16_, mut o16) = (vec![0f32; n * 16], vec![0f32; n * 16]); for i in 0..n { i16_[i * 16] = rg[1][i]; } compat(&h, &i16_, &mut o16, 16); let z: f32 = (0..n).map(|i| o16[i * 16] * rg[0][i]).sum();
        let before: V = s.cfv.clone(); let base = gain(&t, &s, n, &before, &before, z);
        let leaves: Vec<usize> = t.nodes.iter().enumerate().filter(|(_, d)| matches!(d.kind, Kind::Leaf { .. })).map(|(i, _)| i).collect(); let nl = leaves.len();
        let lp: Vec<f32> = leaves.iter().map(|&i| if let Kind::Leaf { pot } = t.nodes[i].kind { pot / t.pot } else { 0.0 }).collect(); let ls: Vec<f32> = leaves.iter().map(|&i| (sp.stack - t.nodes[i].bets[0]) as f32 / t.pot).collect();
        let rs: Vec<[Vec<f32>; 2]> = leaves.iter().map(|&i| [s.reach_at(0, i).to_vec(), s.reach_at(1, i).to_vec()]).collect(); let zs: Vec<[f32; 2]> = rs.iter().map(|r| [r[0].iter().sum(), r[1].iter().sum()]).collect();
        let imp: Vec<f32> = (0..nl).map(|l| lp[l] * (zs[l][0] * zs[l][1] + 0.05 * zs[l][0].max(zs[l][1]) + 0.05 * (zs[l][0] * zs[l][1]).sqrt())).collect(); let mut ord: Vec<usize> = (0..nl).collect(); ord.sort_by(|&x, &y| imp[y].total_cmp(&imp[x])); let top: Vec<usize> = ord[..nleaves.min(nl)].to_vec(); let share = top.iter().map(|&l| lp[l] * zs[l][0] * zs[l][1]).sum::<f32>() / (0..nl).map(|l| lp[l] * zs[l][0] * zs[l][1]).sum::<f32>();
        let deck: Vec<u8> = (0..52u8).filter(|c| !h.board.contains(c)).collect(); let mut rng = Rng::new(id as u64 * 77 + 5); let mut perm = deck.clone(); for i in 0..perm.len() { let j = i + rng.below(perm.len() - i); perm.swap(i, j); } let pick: Vec<u8> = perm[..ncards].to_vec();
        let mut av = vec![[vec![0f32; n], vec![0f32; n]]; nl];      // A, in cfv units (flop pots)
        let half = |c: u8| pick.iter().position(|&x| x == c).unwrap() % 2; let mut cor = vec![[[vec![0f32; n], vec![0f32; n]], [vec![0f32; n], vec![0f32; n]]]; if ncards > 0 { nl } else { 0 }]; let mut seen = [vec![0f32; n], vec![0f32; n]]; let mut terr = (0f64, 0f64, 0f64); let mut tbias = vec![];
        let k = (2 * nl).next_multiple_of(16);
        for &c in &deck {
            let mut bd = h.board.clone(); bd.push(c); let h4 = Hands::new(&bd); let m = h4.n; let e4 = equity_matrix(&h4); let map: Vec<usize> = h4.idx.iter().map(|j| h.idx.binary_search(j).unwrap()).collect();
            let (mut i_, mut o_) = (vec![0f32; m * k], vec![0f32; m * k]); for (g, &j) in map.iter().enumerate() { for l in 0..nl { i_[g * k + 2 * l] = rs[l][1][j]; i_[g * k + 2 * l + 1] = rs[l][0][j]; } }
            NetCtx::Board(st.bind(&h4)).eval(&h4, &e4, &i_, &mut o_, k, &lp, &ls, 0, &mut Default::default());
            for (g, &j) in map.iter().enumerate() { for l in 0..nl { for p in 0..2 { av[l][p][j] += o_[g * k + 2 * l + p] * lp[l] / 45.0; } } }
            if !pick.contains(&c) { continue; }
            let w = half(c); for &j in &map { seen[w][j] += 1.0; } let nb = NetCtx::Board(et.bind(&h4));
            for &l in &top { let zz = [zs[l][0].max(1e-20), zs[l][1].max(1e-20)]; let sub = [0, 1].map(|p| map.iter().map(|&j| rs[l][p][j] / zz[p]).collect::<Vec<f32>>()); if sub[0].iter().sum::<f32>() < 1e-3 || sub[1].iter().sum::<f32>() < 1e-3 { continue; }
                let ts = spec(ls[l] / lp[l], false); let tt = Tree::build(&ts); let mut q = Solver::new(&tt, Board { h: &h4, sd: None, eq: Some(&e4), mass: None, net: Some(&nb) }, ts.stack, &sub[0], &sub[1]); q.every = 1; q.run(Opts::n(titers)); q.eval_average();
                let mut e = 0f64; let mut bias = [0f64; 2]; let mut zc = 0f64;
                for p in 0..2 { let v = q.cfv_at(p, 0); for (g, &j) in map.iter().enumerate() { let d = v[g] * zz[1 - p] - o_[g * k + 2 * l + p]; cor[l][w][p][j] += d * lp[l] / 45.0; let u = (rs[l][p][j] / zz[p] * d / zz[1 - p]) as f64; e += u.abs(); bias[p] += u; } }
                { let mut i2 = vec![0f32; m * 16]; let mut o2 = vec![0f32; m * 16]; for g in 0..m { i2[g * 16] = sub[1][g]; } compat(&h4, &i2, &mut o2, 16); for g in 0..m { zc += (o2[g * 16] * sub[0][g]) as f64; } }
                terr.0 += e / 2.0 / zc; terr.1 += bias[0].abs() / zc; terr.2 += 1.0; tbias.push((l, bias[0] / zc));
            }
        }
        // assemble
        let mut va = before.clone(); for l in 0..nl { for p in 0..2 { va[p][leaves[l] * n..(leaves[l] + 1) * n].copy_from_slice(&av[l][p]); } } let ga = gain(&t, &s, n, &va, &va, z);
        // error of the end-of-flop net against its lesson, weighted by hands really there, per leaf pots
        let (mut ea, mut ba, mut wa) = (0f64, 0f64, 0f64); let mut big = String::new();
        for l in 0..nl { let zz = zs[l]; if zz[0] * zz[1] < 1e-8 { continue; } let w = (zz[0] * zz[1] * lp[l]) as f64; let (mut e, mut bi) = (0f64, 0f64); for p in 0..2 { for j in 0..n { let d = (rs[l][p][j] * (before[p][leaves[l] * n + j] - av[l][p][j])) as f64; e += d.abs(); if p == 0 { bi += d; } } } let sc = (zz[0] * zz[1] * lp[l]) as f64; e /= 2.0 * sc; bi /= sc; ea += w * e; ba += w * bi.abs(); wa += w; if w > 0.02 { big.push_str(&format!(" [spr {:.1} pot {:.1} p {:.3}: err {:.4} oop {:+.4}]", ls[l] / lp[l], lp[l], zz[0] * zz[1], e, bi)); } }
        let mut res = format!("{id} spr {spr:.1} thinks {:.2} A {:.2} (oop {:.2} ip {:.2}) lesson err {:.4} value off {:.4}", 100.0 * (base[0] + base[1]), 100.0 * (ga[0] + ga[1]), 100.0 * ga[0], 100.0 * ga[1], ea / wa, ba / wa);
        if ncards > 0 {
            let mk = |hs: &[usize]| { let mut v = va.clone(); for &l in &top { for p in 0..2 { for j in 0..n { let s_: f32 = hs.iter().map(|&w| seen[w][j]).sum(); if s_ > 0.0 { v[p][leaves[l] * n + j] += 47.0 / s_ * hs.iter().map(|&w| cor[l][w][p][j]).sum::<f32>(); } } } } v };
            let (v0, v1, vb) = (mk(&[0]), mk(&[1]), mk(&[0, 1])); let (x, y, w) = (gain(&t, &s, n, &v0, &v1, z), gain(&t, &s, n, &v1, &v0, z), gain(&t, &s, n, &vb, &vb, z));
            // A values choose, B values score: how much of A's leak is real
            // systematic errors by how strong the hand is: signed (solve - start-of-turn net) and (solve - end-of-flop net), EV in leaf pots
            let mut dump = String::new();
            for &l in &top { let (mut i2, mut o2, mut e2) = (vec![0f32; n * 16], vec![0f32; n * 16], [vec![0f32; n], vec![0f32; n]]); for i in 0..n { i2[i * 16] = rs[l][1][i]; i2[i * 16 + 1] = rs[l][0][i]; } compat(&h, &i2, &mut o2, 16);
                for i in 0..n { for p in 0..2 { let mut q = 0.0; for j in 0..n { q += eq[i * n + j] * rs[l][1 - p][j]; } e2[p][i] = q; } }
                for p in 0..2 { let mut bk = [[0f64; 6]; 10]; for j in 0..n { let m = o2[j * 16 + p]; if m < 1e-4 * zs[l][1 - p] || seen[0][j] < 1.0 || seen[1][j] < 1.0 { continue; } let w = (rs[l][p][j] / zs[l][p].max(1e-20)) as f64; let ev = |x: f32| (x / (lp[l] * m)) as f64;
                    let d: Vec<f64> = (0..2).map(|w| ev(cor[l][w][p][j] * 47.0 / seen[w][j])).collect(); let st = ev(av[l][p][j] - before[p][leaves[l] * n + j]); let b_ = ((((e2[p][j] / m) + 1.0) * 5.0) as usize).min(9);
                    let q = &mut bk[b_]; q[0] += w; q[1] += w * (d[0] + d[1]) / 2.0; q[2] += w * d[0] * d[1]; q[3] += w * st; q[4] += w * (d[0] + st) * (d[1] + st); q[5] += w * st * st; }
                    for (b_, q) in bk.iter().enumerate() { if q[0] > 0.0 { dump += &format!("{id} {spr:.1} {l} {:.2} {:.2} {:.5} {p} {b_} {:.5} {:.7} {:.9} {:.7} {:.9} {:.9}\n", ls[l] / lp[l], lp[l], zs[l][0] * zs[l][1], q[0], q[1], q[2], q[3], q[4], q[5]); } } } }
            if let Ok(f) = std::env::var("DUMP") { use std::io::Write; std::fs::OpenOptions::new().create(true).append(true).open(f).unwrap().write_all(dump.as_bytes()).unwrap(); }
            res += &format!(" | B same-sample {:.2} cross {:.2} | turn-net err {:.4} bias {:.4} leaves cover {:.2}", 100.0 * (w[0] + w[1]), 50.0 * (x[0] + x[1] + y[0] + y[1]), terr.0 / terr.2, terr.1 / terr.2, share);
        }
        println!("{res}{big}"); res
    }).collect();
    let _ = r;
}
