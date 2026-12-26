// rivers <nets> <log> <order> <out> <seconds> <rat model> <slumbot model,...>
// Real rivers, real cards. The bot's own range and the "opponent plays like me" belief come from a fast copy of the bot; the learned belief from models of
// Slumbot fitted to N other hands. Each belief gives a river strategy; each strategy is scored on what Slumbot really held and really did
// (unbiased: AIVAT-style correction at Slumbot's real actions, importance weights for ours, averaged over every hand we could hold).
use engine::{bot::*, cards::*, net::*, opp::*, solver::*, terminal::*, tree::*};
use std::io::Write;
use std::sync::atomic::*;
fn norm(v: &mut [f32]) { let s: f32 = v.iter().sum(); if s > 0.0 { for x in v { *x /= s; } } }
/// P(the action really taken at step k | hand) by a behaviour model, for the player who took it
fn step(m: &OppModel, l1: &[f32], h: &Hands, sp: &Spec, st: usize, seat: usize, past: &[Past], hist: &[Act], k: usize) -> Vec<f32> {
    let t = Tree::build(sp);
    let mut at = 0;
    for a in &hist[..k] { at = t.child(at, *a).unwrap(); }
    let c = t.child(at, hist[k]).unwrap();
    let Kind::Act { first, .. } = t.nodes[at].kind else { panic!() };
    let (_, p) = m.nodes_f(h, &t, sp, st, seat, past, Some(at), l1).pop().unwrap();
    p[(c - first as usize) * h.n..(c - first as usize + 1) * h.n].to_vec()
}
struct Pol { st: Vec<Vec<f32>> }
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let rd = |n: &str| std::fs::read(format!("{}/{n}.rrn", a[1])).unwrap();
    let nets = Nets { pre: PreNet::load(&rd("pre")), flop: Net::load(&rd("flop")), turn: Net::load(&rd("turn")), start: None };
    let cfg = Cfg::default();
    let sh = Shared::new(&nets);
    let lim: u64 = a[5].parse().unwrap();
    let load = |p: &str| OppModel::load(&std::fs::read(p).unwrap());
    let rat = load(&a[6]);
    let sl: Vec<OppModel> = a[7].split(',').map(|p| load(p)).collect();
    let env = |k: &str, d: f32| std::env::var(k).ok().map(|x| x.parse().unwrap()).unwrap_or(d);
    let (iters, lam, broad) = (env("ITERS", 400.0) as usize, env("LAM", 0.9), env("BROAD", 0.1));
    // (range model index or -1 = as the bot believes, trust in the river response model)
    let vars: Vec<(i32, i32, f32)> = std::env::var("VARS").unwrap().split(' ').map(|v| { let q: Vec<&str> = v.split(':').collect(); (q[0].parse().unwrap(), q[1].parse().unwrap(), q[2].parse().unwrap()) }).collect();
    let txt = std::fs::read_to_string(&a[2]).unwrap();
    let all: Vec<&str> = txt.lines().collect();
    let order: Vec<(usize, f64, f64)> = std::fs::read_to_string(&a[3]).unwrap().lines().map(|l| { let q: Vec<&str> = l.split(' ').collect(); (q[0].parse().unwrap(), q[1].parse().unwrap(), q[2].parse().unwrap()) }).collect();
    let fld = |j: &str, k: &str| { let p = j.find(&format!("\"{k}\":")).unwrap() + k.len() + 3; let r = j[p..].trim_start_matches([' ', '"']); r[..r.find([',', '"', '}']).unwrap()].to_string() };
    let cards = |s: &str| (0..s.len() / 2).map(|i| parse_card(&s[2 * i..2 * i + 2]).unwrap()).collect::<Vec<u8>>();
    let out = std::sync::Mutex::new(std::fs::File::create(&a[4]).unwrap());
    let (next, done) = (AtomicUsize::new(std::env::var("SKIP").ok().map(|x| x.parse().unwrap()).unwrap_or(0)), AtomicUsize::new(0));
    let small = std::env::var("SMALL").is_ok();
    let ens: usize = std::env::var("ENSEMBLE").ok().map(|x| x.parse().unwrap()).unwrap_or(0);
    let caps: Vec<f32> = std::env::var("CAPS").map(|v| v.split(' ').map(|x| x.parse().unwrap()).collect()).unwrap_or_default();
    let t0 = std::time::Instant::now();
    std::thread::scope(|sc| for _ in 0..std::env::var("THREADS").ok().map(|x| x.parse().unwrap()).unwrap_or(2usize) { std::thread::Builder::new().stack_size(64 << 20).spawn_scoped(sc, || loop {
        let ix = next.fetch_add(1, Ordering::Relaxed);
        if ix >= order.len() || t0.elapsed().as_secs() > lim { return; }
        let (id, w_pot, key) = order[ix];
        let l = all[id];
        let (me, hole, bot, board, act) = (fld(l, "pos").parse::<usize>().unwrap(), cards(&fld(l, "hole")), cards(&fld(l, "bot")), cards(&fld(l, "board")), fld(l, "action"));
        let opp = 1 - me;
        let c0 = std::time::Instant::now();
        let segs: Vec<Vec<Act>> = act.split('/').map(|s| { let b = s.as_bytes(); let mut v = vec![]; let mut i = 0; while i < b.len() { v.push(match b[i] { b'f' => Act::Fold, b'b' => { let j = (i + 1..b.len()).find(|&j| !b[j].is_ascii_digit()).unwrap_or(b.len()); let x = s[i + 1..j].parse().unwrap(); i = j - 1; Act::Bet(x) } _ => Act::Call }); i += 1; } v }).collect();
        // the preflop solve depends only on the line and the seat: keep its ranges on disk between runs (PRE=folder)
        let mut ok = true;
        let pf = std::env::var("PRE").ok().map(|d| format!("{d}/{me}_{}", act.split('/').next().unwrap()));
        let r: [Vec<f32>; 2] = if let Some(b) = pf.as_ref().and_then(|p| std::fs::read(p).ok()).filter(|b| b.len() == 2652 * 4) {
            let v: Vec<f32> = b.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
            [v[..1326].to_vec(), v[1326..].to_vec()]
        } else {
            let mut hd = Hand::new(&nets, &cfg, me, (hole[0], hole[1]), 20000, 50, 100);
            for (k, x) in segs[0].iter().enumerate() { if 1 - k % 2 == me { if !hd.replay(&sh, *x) { ok = false; break; } } else { hd.opponent(*x); } }
            if !ok { continue; }
            let r = hd.ranges_full(&sh);
            if let Some(p) = &pf { let t = format!("{p}.{}{:?}", std::process::id(), std::thread::current().id()); std::fs::write(&t, r.iter().flatten().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap(); std::fs::rename(&t, p).unwrap(); }
            r
        };
        let c1 = c0.elapsed();
        let mut mine = r[me].clone();
        // beliefs about them: index 0 as the bot does it, then one per model
        let mut bel: Vec<Vec<f32>> = std::iter::once(r[opp].clone()).chain(sl.iter().map(|_| vec![1.0 / 1326.0; 1326])).collect();
        let (mut pot, mut stack, mut past) = (0i32, 20000i32, vec![]);
        for s in 0..3 {
            let h = Hands::new(&board[..[0, 3, 4][s]]);
            let sp = Spec { pot, stack, bets: if s == 0 { [100, 50] } else { [0, 0] }, first: if s == 0 { 1 } else { 0 }, min_bet: 100, river: false, sizes: vec![vec![0.35, 0.5, 0.75, 1.0, 1.4, 2.0]], allin: true, history: segs[s].clone(), max_raises: 2, guest: None, mid: None, narrow: None, shallow: f32::MAX };
            let old = bel[0].clone();
            let mut ft = vec![0f32; h.n * engine::feat::F];
            engine::feat::fast(&h, &mut ft);
            let lr = rat.first(h.n, &ft);
            let ls: Vec<Vec<f32>> = sl.iter().map(|m| m.first(h.n, &ft)).collect();
            let mut bets = sp.bets;
            let mut pb = Past { bets: [0, 0], last: -1 };
            for (k, x) in segs[s].iter().enumerate() {
                let p = if s == 0 { 1 - k % 2 } else { k % 2 };
                let ap = |r: &mut Vec<f32>, l: &[f32], eps: f32| { let mut z = 0.0; let mut g = 0.0; for (i, &j) in h.idx.iter().enumerate() { z += r[j as usize]; g += r[j as usize] * l[i]; } let g = g / z.max(1e-20); for (i, &j) in h.idx.iter().enumerate() { r[j as usize] *= (1.0 - eps) * l[i] + eps * g; } norm(r); };
                if p == me { if s > 0 { let l = step(&rat, &lr, &h, &sp, s, p, &past, &segs[s], k); ap(&mut mine, &l, 0.0); } }
                else {
                    if s > 0 { let l = step(&rat, &lr, &h, &sp, s, p, &past, &segs[s], k); ap(&mut bel[0], &l, 0.0); }
                    for (q, m) in sl.iter().enumerate() { let l = step(m, &ls[q], &h, &sp, s, p, &past, &segs[s], k); ap(&mut bel[q + 1], &l, 0.02); }
                }
                match x { Act::Bet(v) => { bets[p] = *v; pb.bets[p] += 1; pb.last = p as i8; } Act::Call => bets[p] = bets[0].max(bets[1]), _ => {} }
            }
            let b = bets[0].max(bets[1]);
            pot += 2 * b; stack -= b; past.push(pb);
            norm(&mut bel[0]);
            let mut old = old; norm(&mut old);
            if s > 0 { for (x, o) in bel[0].iter_mut().zip(&old) { *x = (1.0 - broad) * *x + broad * o; } }
            // the next cards
            let nb = &board[..[3, 4, 5][s]];
            for v in bel.iter_mut().chain(std::iter::once(&mut mine)) { for (i, &(x, y)) in combos().iter().enumerate() { if nb.contains(&x) || nb.contains(&y) { v[i] = 0.0; } } norm(v); }
        }
        let h = Hands::new(&board);
        let n = h.n;
        let sd = Showdown::new(&h);
        let loc = |r: &[f32]| { let mut v: Vec<f32> = h.idx.iter().map(|&i| r[i as usize]).collect(); norm(&mut v); v };
        let my = loc(&mine);
        let mut bl: Vec<Vec<f32>> = bel.iter().map(|b| loc(b)).collect();
        if ens > 1 { let v: Vec<f32> = (0..n).map(|x| (1..=ens).map(|q| bl[q][x]).sum::<f32>() / ens as f32).collect(); bl[1] = v; }
        let oi = h.c.iter().position(|&c| combo_index(c.0, c.1) == combo_index(bot[0], bot[1])).unwrap();
        // weight on the real hand against knowing nothing, given our own cards
        let score = |r: &[f32]| { let (mut t, mut k) = (0f64, 0f64); for (i, &(x, y)) in h.c.iter().enumerate() { if x == hole[0] || x == hole[1] || y == hole[0] || y == hole[1] { continue; } t += r[i] as f64; k += 1.0; } (0.99 * r[oi] as f64 / t * k + 0.01).ln() };
        let c2 = c0.elapsed();
        let line = &segs[3];
        let sp = Spec { pot, stack, bets: [0, 0], first: 0, min_bet: 100, river: true, sizes: if small { vec![cfg.sizes[3][0].clone(), vec![0.75], vec![1.0]] } else { cfg.sizes[3].clone() }, allin: true, history: line.clone(), max_raises: if small { 2 } else { cfg.max_raises[3] }, guest: None, mid: None, narrow: None, shallow: f32::MAX };
        let tree = Tree::build(&sp);
        let mut path = vec![0usize];
        for a in line { match tree.child(*path.last().unwrap(), *a) { Some(c) => path.push(c), None => { ok = false; break; } } }
        if !ok { continue; }
        // Slumbot's river play by the largest model: the control variate, and the yardstick for the claimed gain
        let mut ft = vec![0f32; n * engine::feat::F];
        engine::feat::fast(&h, &mut ft);
        let used: Vec<bool> = (0..sl.len()).map(|q| q + 1 == sl.len() || vars.iter().any(|v| v.0 != -2 && v.2 > 0.0 && v.1 as usize == q) || q < ens).collect();
        let mut pols: Vec<Vec<(usize, Vec<f32>)>> = sl.iter().enumerate().map(|(q, m)| if used[q] { m.nodes_f(&h, &tree, &sp, 3, opp, &past, None, &m.first(n, &ft)) } else { vec![] }).collect();
        let c3 = c0.elapsed();
        // ENSEMBLE=k: the first k models act as one, their average
        if ens > 1 { for j in 0..pols[0].len() { let m = pols[0][j].1.len(); let v: Vec<f32> = (0..m).map(|x| (0..ens).map(|q| pols[q][j].1[x]).sum::<f32>() / ens as f32).collect(); pols[0][j].1 = v; } }
        let resp = pols.last().unwrap().clone();
        let solve = |theirs: &[f32], model: Option<(usize, f32)>, tilt: f32| -> (Pol, [f64; 1]) {
            let (r0, r1): (&[f32], &[f32]) = if me == 0 { (&my, theirs) } else { (theirs, &my) };
            let mut s = Solver::new(&tree, Board { h: &h, sd: Some(&sd), eq: None, mass: None, net: None }, stack, r0, r1);
            s.every = 1;
            if let Some((m, p)) = model { s.trust = p; s.model = if m == 99 { (0..tree.nodes.len()).filter_map(|i| if let Kind::Act { player, n: na, .. } = tree.nodes[i].kind { if player as usize == opp { Some((i, vec![1.0 / na as f32; na as usize * n])) } else { None } } else { None }).collect() } else { pols[m].clone() }; }
            s.run(Opts::n(iters));
            s.eval_average();
            let st = (0..tree.nodes.len()).map(|i| if let Kind::Act { player, n: na, .. } = tree.nodes[i].kind {
                let mut v = s.strat_node(i).to_vec();
                if player as usize == me { for x in 0..n { let mut z = 0.0; for a in 0..na as usize { let q = &mut v[a * n + x]; if *q < 0.03 { *q = 0.0; } z += *q; } for a in 0..na as usize { v[a * n + x] /= z; } } }
                v
            } else { vec![] }).collect();
            if tilt == 0.0 { return (Pol { st }, [0.0]); }
            let mut st: Vec<Vec<f32>> = st;
            for i in 0..tree.nodes.len() { if let Kind::Act { player, first, n: na, .. } = tree.nodes[i].kind { if player as usize == me {
                let na = na as usize;
                let (mut q, mut o) = (vec![0f32; n * 16], vec![0f32; n * 16]);
                for x in 0..n { q[x * 16] = s.reach_at(opp, i)[x]; }
                compat(&h, &q, &mut o, 16);
                let top = tree.nodes[i].bets[0].max(tree.nodes[i].bets[1]);
                let bonus: Vec<f32> = (0..na).map(|a| match tree.nodes[first as usize + a].act { Act::Bet(x) => { let f = (x - top) as f32 / (pot + 2 * top) as f32; if top > 0 { 0.08 * (pot + top) as f32 / pot as f32 } else if f > 1.2 { 0.015 } else if f > 0.6 { 0.013 } else { 0.006 } } _ => 0.0 }).collect();
                for x in 0..n {
                    let m = o[x * 16]; if m < 1e-7 { continue; }
                    let mut b = (f32::MIN, 0);
                    for a in 0..na { let v = s.cfv[me][(first as usize + a) * n + x] / m + bonus[a]; if v > b.0 { b = (v, a); } }
                    for a in 0..na { let v = &mut st[i][a * n + x]; *v = (1.0 - tilt) * *v + if a == b.1 { tilt } else { 0.0 }; }
                }
            } } }
            (Pol { st }, [0.0])
        };
        // value of my strategy against a given opposing range: (they reply by the model, they reply perfectly)
        let judge = |p: &Pol, theirs: &[f32]| -> (f64, f64) {
            let (r0, r1): (&[f32], &[f32]) = if me == 0 { (&my, theirs) } else { (theirs, &my) };
            let mut s = Solver::new(&tree, Board { h: &h, sd: Some(&sd), eq: None, mass: None, net: None }, stack, r0, r1);
            for i in 0..tree.nodes.len() { if let Kind::Act { player, .. } = tree.nodes[i].kind { if player as usize == me { s.frozen.push((i, p.st[i].clone())); } } }
            for (i, q) in &resp { s.frozen.push((*i, q.clone())); }
            s.eval_average();
            let mut o = vec![0f32; n * 16]; let mut i16_ = vec![0f32; n * 16];
            for x in 0..n { i16_[x * 16] = my[x]; }
            compat(&h, &i16_, &mut o, 16);
            let z: f64 = (0..n).map(|x| (theirs[x] * o[x * 16]) as f64).sum();
            let val = -(0..n).map(|x| theirs[x] as f64 * s.cfv[opp][x] as f64).sum::<f64>() / z;
            let mut v = s.cfv[opp].clone();
            for i in (0..tree.nodes.len()).rev() { if let Kind::Act { player, first, n: na, .. } = tree.nodes[i].kind {
                let (lo, hi) = v.split_at_mut(first as usize * n);
                let d = &mut lo[i * n..(i + 1) * n];
                d.copy_from_slice(&hi[..n]);
                for a in 1..na as usize { for (x, &y) in d.iter_mut().zip(&hi[a * n..(a + 1) * n]) { *x = if player as usize == opp { x.max(y) } else { *x + y }; } }
            } }
            (val, -(0..n).map(|x| theirs[x] as f64 * v[x] as f64).sum::<f64>() / z)
        };
        // --- the real test
        let live: Vec<f32> = { let c = h.c[oi]; let mut v: Vec<f32> = h.c.iter().zip(&my).map(|(q, &x)| if q.0 == c.0 || q.0 == c.1 || q.1 == c.0 || q.1 == c.1 { 0.0 } else { x }).collect(); norm(&mut v); v };
        let shat: std::collections::HashMap<usize, Vec<f64>> = resp.iter().map(|(i, q)| (*i, { let na = q.len() / n; (0..na).map(|a| q[a * n + oi] as f64).collect() })).collect();
        fn ev(t: &Tree, i: usize, me: usize, r: &[f32], p: &Pol, sh: &std::collections::HashMap<usize, Vec<f64>>, sg: &[f32]) -> f64 {
            let n = r.len();
            match t.nodes[i].kind {
                Kind::Fold { loser, amt } => { let z: f32 = r.iter().sum(); (if loser as usize == me { -amt } else { amt }) as f64 * z as f64 }
                Kind::Show { amt } => amt as f64 * r.iter().zip(sg).map(|(x, y)| x * y).sum::<f32>() as f64,
                Kind::Act { player, first, n: na, .. } => (0..na as usize).map(|a| if player as usize == me { let q: Vec<f32> = r.iter().zip(&p.st[i][a * n..(a + 1) * n]).map(|(x, y)| x * y).collect(); if q.iter().any(|&x| x > 0.0) { ev(t, first as usize + a, me, &q, p, sh, sg) } else { 0.0 } } else { let w = sh[&i][a]; if w > 0.0 { w * ev(t, first as usize + a, me, r, p, sh, sg) } else { 0.0 } }).sum(),
                _ => unreachable!(),
            }
        }
        let sg: Vec<f32> = sd.strength.iter().map(|&s| (s > sd.strength[oi]) as i32 as f32 - (s < sd.strength[oi]) as i32 as f32).collect();
        let base = solve(&bl[0], None, 0.0).0;
        // how likely my real actions were under the behaviour strategy, given their hand
        let reach = |p: &Pol| -> Vec<f64> { let mut r = live.clone(); let mut o = vec![1.0]; for w in path.windows(2) { if let Kind::Act { player, first, .. } = tree.nodes[w[0]].kind { if player as usize == me { let a = w[1] - first as usize; for (x, s) in r.iter_mut().zip(&p.st[w[0]][a * n..(a + 1) * n]) { *x *= s; } } } o.push(r.iter().sum::<f32>() as f64); } o };
        let pb = reach(&base);
        let mut cal = String::new();
        { let mut r = live.clone(); for w in path.windows(2) { if let Kind::Act { player, first, n: na, .. } = tree.nodes[w[0]].kind { if player as usize == me {
            let z: f32 = r.iter().sum();
            let top = tree.nodes[w[0]].bets[0].max(tree.nodes[w[0]].bets[1]);
            for a in 0..na as usize { let q: f32 = r.iter().zip(&base.st[w[0]][a * n..(a + 1) * n]).map(|(x, s)| x * s).sum::<f32>() / z; cal += &format!(" {}{}{:.4}{}", if top > 0 { "F" } else { "U" }, match tree.nodes[first as usize + a].act { Act::Fold => "f:".into(), Act::Call => "c:".into(), Act::Bet(x) => format!("{:.2}:", (x - top) as f32 / (pot + 2 * top) as f32) }, q, if first as usize + a == w[1] { "*" } else { "" }); }
            let a = w[1] - first as usize; for (x, s) in r.iter_mut().zip(&base.st[w[0]][a * n..(a + 1) * n]) { *x *= s; }
        } } } }
        let real = |p: &Pol| -> (f64, f64, f64) {
            let g0 = ev(&tree, 0, me, &live, p, &shat, &sg);
            let mut tot = g0;
            let mut cap = g0;
            let mut r = live.clone();
            for (k, w) in path.windows(2).enumerate() { if let Kind::Act { player, first, n: na, .. } = tree.nodes[w[0]].kind {
                if player as usize == me { let a = w[1] - first as usize; for (x, s) in r.iter_mut().zip(&p.st[w[0]][a * n..(a + 1) * n]) { *x *= s; } }
                else { let e: Vec<f64> = (0..na as usize).map(|a| ev(&tree, first as usize + a, me, &r, p, &shat, &sg)).collect(); let m: f64 = e.iter().zip(&shat[&w[0]]).map(|(x, y)| x * y).sum(); tot += (e[w[1] - first as usize] - m) / pb[k].max(0.01); cap += (e[w[1] - first as usize] - m) / pb[k].max(0.1); }
            } }
            (tot / pot as f64, g0 / pot as f64, cap / pot as f64)
        };
        let mix = |k: i32| -> Vec<f32> { if k < 0 { bl[0].clone() } else { let mut v: Vec<f32> = bl[0].iter().zip(&bl[k as usize + 1]).map(|(b, m)| (1.0 - lam) * b + lam * m).collect(); norm(&mut v); v } };
        let truth = &bl[sl.len()];
        let mut row = format!("{id} {w_pot} {key:e} {me} {:.4}", pb.last().unwrap());
        for b in &bl { row += &format!(" {:.4}", score(b)); }
        // raw parts: "K k pbase reachv diff" at every decision of theirs, so that any cut chosen BEFORE their action can be applied later
        let raw = |p: &Pol| -> String {
            let mut o = String::new();
            let mut r = live.clone();
            for (k, w) in path.windows(2).enumerate() { if let Kind::Act { player, first, n: na, .. } = tree.nodes[w[0]].kind {
                if player as usize == me { let a = w[1] - first as usize; for (x, s) in r.iter_mut().zip(&p.st[w[0]][a * n..(a + 1) * n]) { *x *= s; } }
                else { let e: Vec<f64> = (0..na as usize).map(|a| ev(&tree, first as usize + a, me, &r, p, &shat, &sg)).collect(); let m: f64 = e.iter().zip(&shat[&w[0]]).map(|(x, y)| x * y).sum(); o += &format!(" {:.5}:{:.6}", pb[k], (e[w[1] - first as usize] - m) / pot as f64); }
            } }
            o
        };
        let mut raws = format!(" @{}", raw(&base));
        let f = |p: &Pol| { let (x, g, cp) = real(p); let (v, br) = judge(p, truth); let (_, bb) = judge(p, &bl[0]); format!(" | {x:.5} {g:.5} {v:.5} {br:.5} {bb:.5} {cp:.5}") };
        row += &f(&base);
        for &(k, m, p) in &vars { let q = if k == -2 { solve(&bl[0], None, p).0 } else { solve(&mix(k), if p > 0.0 { Some((m as usize, p)) } else { None }, 0.0).0 }; row += &f(&q); raws += &format!(" @{}", raw(&q));
            // stay close: no action may be played more than (c + 1) times as often as the balanced solve plays it with that hand
            for &c in &caps { let st = (0..tree.nodes.len()).map(|i| if let Kind::Act { player, n: na, .. } = tree.nodes[i].kind { let mut v = q.st[i].clone(); if player as usize == me { let b = &base.st[i]; for x in 0..n { let mut z = 0.0; for a in 0..na as usize { let t = &mut v[a * n + x]; *t = t.min(c * b[a * n + x]); z += *t; } for a in 0..na as usize { v[a * n + x] += (1.0 - z) * b[a * n + x]; } } } v } else { vec![] }).collect(); let q2 = Pol { st }; row += &f(&q2); raws += &format!(" @{}", raw(&q2)); } }
        writeln!(out.lock().unwrap(), "{row} #{cal} {raws}").unwrap();
        done.fetch_add(1, Ordering::Relaxed);
        if std::env::var("TIME").is_ok() { eprintln!("{} nodes, pre {:.2} belief {:.2} replies {:.2} rest {:.2}", tree.nodes.len(), c1.as_secs_f32(), (c2 - c1).as_secs_f32(), (c3 - c2).as_secs_f32(), (c0.elapsed() - c3).as_secs_f32()); }
    }).unwrap(); });
    println!("{} rivers in {:.0}s", done.into_inner(), t0.elapsed().as_secs_f64());
}
