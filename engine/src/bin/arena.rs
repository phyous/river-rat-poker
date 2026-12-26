// Head-to-head matches on this machine.
//   arena <A> <B> <hands> <seed> [threads]
// A player is a nets directory with optional settings: work/nets/g0:purify=0:iters=0.5
// or a simple bot: station, random, nit, maniac; or lbr / lbr-fc, the local-best-response
// exploiter, which reads its opponent's exact strategy (fc: may only fold or call).  Reports A's result in bb/100,
// raw and with the unbiased luck adjustment (see score.rs), using mirrored deals.
use engine::{bot::*, cards::*, net::*, score, tree::*};
use rayon::prelude::*;

enum Player { Rat(Box<(Nets, Cfg, Shared)>), Simple(String), Clone(engine::opp::OppModel) }

fn load(s: &str) -> Player {
    if ["station", "random", "nit", "maniac", "lbr", "lbr-fc"].contains(&s) { return Player::Simple(s.into()); }
    // clone=model.rrn : plays the way a trained opponent model predicts
    if let Some(f) = s.strip_prefix("clone=") { return Player::Clone(engine::opp::OppModel::load(&std::fs::read(f).unwrap())); }
    let mut it = s.split(':');
    let dir = it.next().unwrap();
    let rd = |n: &str| std::fs::read(format!("{dir}/{n}.rrn")).unwrap_or_else(|e| panic!("{dir}/{n}.rrn {e}"));
    let nets = Nets { pre: PreNet::load(&rd("pre")), flop: Net::load(&rd("flop")), turn: Net::load(&rd("turn")), start: None };
    let mut nets = nets;
    let mut cfg = Cfg::default();
    for kv in it { if let Some(d) = kv.strip_prefix("start=") { let l = |n: &str| Net::load(&std::fs::read(format!("{d}/{n}.rrn")).unwrap()); nets.start = Some([l("f"), l("t"), l("r")]); } else { cfg.set(kv); } }
    let sh = Shared::new(&nets);
    Player::Rat(Box::new((nets, cfg, sh)))
}

/// Simple opponents see their cards and the pot, nothing else.
fn simple(kind: &str, st: &State, hole: (u8, u8), r: &mut Rng) -> Act {
    let me = st.turn;
    let to_call = st.bets[1 - me] - st.bets[me];
    let pot = st.pot + st.bets[0] + st.bets[1];
    let can = st.stack > st.bets[1 - me];
    let raise = |f: f32| { let x = (st.bets[1 - me] + (f * (pot + to_call) as f32) as i32).max(st.bets[1 - me] + st.last_raise.max(100)); Act::Bet(x.min(st.stack)) };
    let strength = if st.board.is_empty() { let (a, b) = ((hole.0 >> 2) as f32, (hole.1 >> 2) as f32); if a == b { 0.6 + a / 30.0 } else { (a + b) / 26.0 } }
        else { let cat = eval(mask(&st.board) | bit(hole.0) | bit(hole.1)) >> 20; let bc = if st.board.len() == 5 { eval(mask(&st.board)) >> 20 } else { 0 }; 0.25 + 0.3 * (cat as f32 - bc as f32) };
    let u = r.f();
    match kind {
        "station" => Act::Call,
        "random" => if to_call > 0 && u < 0.33 { Act::Fold } else if can && u > 0.75 { raise(0.3 + 1.5 * r.f()) } else { Act::Call },
        "maniac" => if can && u < 0.6 { raise(1.0) } else if to_call > 0 && strength < 0.3 && u > 0.8 { Act::Fold } else { Act::Call },
        _ => if strength > 0.8 && can { raise(0.7) } else if to_call > 0 && strength < 0.55 { Act::Fold } else { Act::Call },
    }
}

/// Local best response: assume both sides check it down afterwards, and pick the best action now
/// against the opponent's true range and its true reply to every bet size tried.
fn lbr(bot: &Hand, sh: &Shared, st: &State, hole: (u8, u8), bets: bool) -> Act {
    let mut b = bot.clone();
    let range = b.my_range_now(sh);
    let me = st.turn;
    let to_call = (st.bets[1 - me] - st.bets[me]) as f64;
    let pot = (st.pot + st.bets[0] + st.bets[1]) as f64;
    let eq = |w: &[f32]| 0.5 - 0.5 * b.range_equity(sh, b.street, w, hole); // my share of the pot
    let q = eq(&range);
    let mut best = (Act::Call, q * pot - (1.0 - q) * to_call);
    if to_call > 0.0 && best.1 < 0.0 { best = (Act::Fold, 0.0); }
    if bets && st.stack > st.bets[1 - me] {
        let base = st.bets[1 - me];
        let min = (base + st.last_raise.max(100)).min(st.stack);
        let mut tried = vec![];
        for f in [0.5f64, 1.0, 2.0, 1e9] {
            let x = ((base as f64 + f * (pot + to_call)).min(st.stack as f64) as i32).max(min);
            if tried.contains(&x) { continue; }
            tried.push(x);
            let mut c = bot.clone();
            c.opponent(Act::Bet(x));
            let (acts, pol) = c.policy(sh);
            let n = c.ctx.h.n;
            let k = acts.iter().position(|a| *a == Act::Fold).unwrap();
            let (mut fold, mut tot) = (0f64, 0f64);
            let mut stay = vec![0f32; 1326];
            for (i, &j) in c.ctx.h.idx.iter().enumerate() {
                let o = c.ctx.h.c[i];
                if o.0 == hole.0 || o.0 == hole.1 || o.1 == hole.0 || o.1 == hole.1 { continue; }
                let w = range[j as usize];
                tot += w as f64;
                fold += (w * pol[k * n + i]) as f64;
                stay[j as usize] = w * (1.0 - pol[k * n + i]);
            }
            let fp = if tot > 0.0 { fold / tot } else { 0.0 };
            let q = eq(&stay);
            let risk = (x - st.bets[me]) as f64;
            let win = pot + (x - base) as f64;
            let u = fp * pot + (1.0 - fp) * (q * win - (1.0 - q) * risk);
            if u > best.1 { best = (Act::Bet(x), u); }
        }
    }
    best.0
}

fn clone_act(m: &engine::opp::OppModel, st: &State, hole: (u8, u8), log: &[Vec<Act>], r: &mut Rng) -> Act {
    let s = log.len() - 1;
    let past: Vec<engine::opp::Past> = log[..s].iter().enumerate().map(|(q, l)| { let mut p = engine::opp::Past { bets: [0, 0], last: -1 }; for (k, a) in l.iter().enumerate() { let w = if q == 0 { 1 - k % 2 } else { k % 2 }; if let Act::Bet(_) = a { p.bets[w] += 1; p.last = w as i8; } } p }).collect();
    let hist = log[s].clone();
    let sp = Spec { pot: st.pot, stack: st.stack, bets: if s == 0 { [100, 50] } else { [0, 0] }, first: if s == 0 { 1 } else { 0 }, min_bet: 100, river: s == 3, sizes: vec![vec![0.5, 1.0]], allin: true, history: hist.clone(), max_raises: 6, guest: None, mid: None, narrow: None, shallow: f32::MAX };
    let t = Tree::build(&sp);
    let mut node = 0;
    for a in &hist { node = t.child(node, *a).unwrap(); }
    let h = Hands::new(&st.board);
    let (_, p) = m.at(&h, &t, &sp, s, st.turn, &past, node);
    let i = h.c.iter().position(|&c| combo_index(c.0, c.1) == combo_index(hole.0, hole.1)).unwrap();
    let Kind::Act { first, n, .. } = t.nodes[node].kind else { unreachable!() };
    let mut u = r.f();
    for a in 0..n as usize { let q = p[a * h.n + i]; if u < q { return t.nodes[first as usize + a].act; } u -= q; }
    Act::Call
}

struct State { pot: i32, stack: i32, bets: [i32; 2], turn: usize, last_raise: i32, acts: usize, board: Vec<u8> }

/// Returns (raw chips, adjusted chips) for player `a`, who sits in `seat`.
fn hand(a: &Player, b: &Player, seat: usize, deck: &[u8], r: &mut Rng, judges: Option<&score::Judges>) -> (f64, Option<score::Parts>) {
    let holes = [(deck[0], deck[1]), (deck[2], deck[3])]; // by player: a, b
    let who = |s: usize| if s == seat { 0 } else { 1 };
    let pl = [a, b];
    let mut hs: Vec<Option<Hand>> = (0..2).map(|i| match pl[i] { Player::Rat(x) => Some(Hand::new(&x.0, &x.1, if i == 0 { seat } else { 1 - seat }, holes[i], 20000, 50, 100)), _ => None }).collect();
    let sh = |i: usize| if let Player::Rat(x) = pl[i] { &x.2 } else { unreachable!() };
    let mut st = State { pot: 0, stack: 20000, bets: [100, 50], turn: 1, last_raise: 100, acts: 0, board: vec![] };
    let mut log: Vec<Vec<Act>> = vec![vec![]]; // actions by street
    let win = loop {
        let i = who(st.turn);
        let act = if let Some(h) = hs[i].as_mut() { h.act(sh(i), r) } else if matches!(pl[i], Player::Simple(k) if k.starts_with("lbr")) {
            lbr(hs[1 - i].as_ref().unwrap(), sh(1 - i), &st, holes[i], matches!(pl[i], Player::Simple(k) if k == "lbr"))
        } else if let Player::Clone(m) = pl[i] { clone_act(m, &st, holes[i], &log, r)
        } else { let k = if let Player::Simple(k) = pl[i] { k } else { unreachable!() }; let a = simple(k, &st, holes[i], r); if a == Act::Fold && st.bets[0] == st.bets[1] { Act::Call } else { a } };
        log.last_mut().unwrap().push(act);
        if let Some(h) = hs[1 - i].as_mut() { h.opponent(act); }
        let (me, op) = (st.turn, 1 - st.turn);
        let mut close = false;
        match act {
            Act::Fold => { let lost = st.pot / 2 + st.bets[me]; break if i == 0 { -lost } else { lost }; }
            Act::Call => { st.bets[me] = st.bets[op]; close = st.acts > 0; }
            Act::Bet(x) => { assert!(x > st.bets[op] && x <= st.stack); st.last_raise = x - st.bets[op]; st.bets[me] = x; }
        }
        st.acts += 1;
        st.turn = op;
        if close {
            let allin = st.bets[0] >= st.stack;
            st.pot += 2 * st.bets[0];
            if allin || st.board.len() == 5 {
                let m = mask(&deck[4..9]);
                let e = |h: (u8, u8)| eval(m | bit(h.0) | bit(h.1));
                let (x, y) = (e(holes[0]), e(holes[1]));
                break if x > y { st.pot / 2 } else if x < y { -st.pot / 2 } else { 0 };
            }
            st.stack -= st.bets[0];
            st.bets = [0, 0];
            st.turn = 0;
            st.acts = 0;
            st.last_raise = 100;
            let k = st.board.len();
            let e = if k == 0 { 3 } else { k + 1 };
            let new = deck[4 + k..4 + e].to_vec();
            st.board.extend(&new);
            log.push(vec![]);
            for j in 0..2 { if let Some(h) = hs[j].as_mut() { h.next_street(sh(j), &new); } }
        }
    } as f64;
    let parts = hs[0].as_mut().map(|h| score::parts(h, sh(0), holes[1], win, judges));
    (win, parts)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (pa, pb) = (load(&a[1]), load(&a[2]));
    let n: usize = a[3].parse().unwrap();
    let seed: u64 = a[4].parse().unwrap();
    if let Some(t) = a.get(5) { rayon::ThreadPoolBuilder::new().num_threads(t.parse().unwrap()).stack_size(32 << 20).build_global().unwrap(); }
    // JUDGES=dir with t.rrn and r.rrn (start-of-street nets) sharpens the luck adjustment
    let judges = std::env::var("JUDGES").ok().map(|d| { let l = |n: &str| Net::load(&std::fs::read(format!("{d}/{n}.rrn")).unwrap()); score::Judges { turn: l("t"), river: l("r") } });
    let t0 = std::time::Instant::now();
    // each pair of hands uses one deck twice with seats and cards swapped, so the pair is the unit of variance
    let ranks = std::sync::Mutex::new(vec![]);
    let so_far = std::sync::Mutex::new((0usize, 0f64, 0f64));
    let v: Vec<[f64; 6]> = (0..n / 2).into_par_iter().map(|i| {
        let mut r = Rng::new(seed.wrapping_mul(0x5851_F42D).wrapping_add(i as u64));
        let d = r.deal(9, &[]);
        let mut e = d.clone();
        e.swap(0, 2);
        e.swap(1, 3);
        let mut o = [0.0; 6];
        for (s, k) in [(1, &d), (0, &e)] {
            let (w, p) = hand(&pa, &pb, s, k, &mut r, judges.as_ref());
            o[0] += w / 2.0;
            if let Some(q) = p.as_ref().and_then(|p| p.rank) { ranks.lock().unwrap().push(q); }
            match p { Some(p) => for (x, y) in o[1..].iter_mut().zip([p.total(), p.terminal, p.deal, p.cards, p.dice]) { *x += y / 2.0; }, None => o[1] += w / 2.0 }
        }
        let mut g = so_far.lock().unwrap();
        *g = (g.0 + 1, g.1 + o[1], g.2 + o[1] * o[1]);
        if g.0 % 250 == 0 { let (k, m) = (g.0 as f64, g.1 / g.0 as f64); eprintln!("{} hands, adjusted {m:+.1} ± {:.1}, {:.1} hands/s", g.0 * 2, 1.96 * ((g.2 / k - m * m) / k).sqrt(), 2.0 * k / t0.elapsed().as_secs_f64()); }
        o
    }).collect();
    let stat = |f: &dyn Fn(&[f64; 6]) -> f64| { let m = v.iter().map(|x| f(x)).sum::<f64>() / v.len() as f64; let q = v.iter().map(|x| (f(x) - m).powi(2)).sum::<f64>() / v.len() as f64; (m, 1.96 * (q / v.len() as f64).sqrt()) };
    for (nm, k) in [("raw", 0), ("adjusted", 1)] { let (m, c) = stat(&|x| x[k]); println!("{nm:9} {m:+8.1} ± {c:.1} bb/100"); }
    let (m, c) = stat(&|x| x[0] - x[1]);
    println!("raw-adj   {m:+8.1} ± {c:.1}  (must include 0)");
    for (nm, k) in [("deal", 3), ("cards", 4), ("dice", 5)] { let (m, c) = stat(&|x| x[k]); println!("  {nm:7} {m:+8.2} ± {c:.2}  (must include 0)"); }
    let q = ranks.into_inner().unwrap();
    if q.len() > 50 {
        // mid-ranks average exactly 1/2 when hands are drawn from the claimed range
        let m = q.iter().sum::<f64>() / q.len() as f64;
        let sd = (q.iter().map(|x| (x - m).powi(2)).sum::<f64>() / q.len() as f64 / q.len() as f64).sqrt();
        println!("range check: mean rank {m:.4} ± {:.4} over {} river showdowns (must include 0.5)", 1.96 * sd, q.len());
    }
    println!("RESULT {:.2} {:.2} hands {} in {:.0}s ({:.1}/s)", stat(&|x| x[1]).0, stat(&|x| x[1]).1, v.len() * 2, t0.elapsed().as_secs_f64(), v.len() as f64 * 2.0 / t0.elapsed().as_secs_f64());
}
