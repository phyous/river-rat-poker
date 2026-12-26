//! One training spot: random board, ranges and stack depth, solved for both players' values.
use crate::{cards::*, net::*, ranges::*, solver::*, terminal::*, tree::*};

/// Bet sizes of the training game, per raise depth, and how many raises. MENU=rich matches what the live bot may do on the river;
/// MENU=mid is most of that for twice the cost of the basic menu. Hand values in the basic game are off by 0.0064 pots (bin/menu).
pub fn menu() -> (Vec<Vec<f32>>, u8) {
    static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match M.get_or_init(|| match std::env::var("MENU").as_deref() { Ok("rich") => 2, Ok("mid") => 1, _ => 0 }) {
        2 => (vec![vec![0.25, 0.5, 0.75, 1.0, 1.5, 2.5], vec![0.4, 0.75, 1.25], vec![0.6, 1.0], vec![1.0]], 4),
        1 => (vec![vec![0.25, 0.5, 1.0, 2.0], vec![0.5, 1.0], vec![1.0]], 3),
        _ => (gen_sizes(), 3),
    }
}
pub fn gen_sizes() -> Vec<Vec<f32>> { vec![vec![0.33, 0.75, 1.5], vec![0.75], vec![1.0]] }

pub struct Sample { pub board: Vec<u8>, pub spr: f32, pub r: [Vec<f32>; 2], pub v: [Vec<f32>; 2] }

/// EV per hand (pots) given the opponent holds something compatible.
pub fn evs(h: &Hands, cfv: &[f32], opp: &[f32]) -> Vec<f32> {
    let n = h.n;
    let (mut i, mut o) = (vec![0f32; n * 16], vec![0f32; n * 16]);
    for x in 0..n { i[x * 16] = opp[x]; }
    compat(h, &i, &mut o, 16);
    (0..n).map(|x| if o[x * 16] > 1e-6 { cfv[x] / o[x * 16] } else { 0.0 }).collect()
}

/// SHALLOW=1: no deep all-in as a first bet on the flop and turn (see Spec::shallow)
fn shallow_only() -> bool { static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *S.get_or_init(|| std::env::var("SHALLOW").is_ok()) }
pub fn spec(spr: f32, river: bool) -> Spec {
    let pot = 100_000;
    let (sizes, max_raises) = menu();
    Spec { pot, stack: (spr * pot as f32) as i32, bets: [0, 0], first: 0, min_bet: 500, river, sizes, allin: true, history: vec![], max_raises: max_raises as _, guest: None, mid: None, narrow: None, shallow: if shallow_only() { 12.0 } else { f32::MAX } }
}

pub fn river_spot(r: &mut Rng, h: &Hands, sd: &Showdown, iters: usize) -> Sample {
    let spr = random_spr(r);
    let rg = [random_range(r, h, &sd.order), random_range(r, h, &sd.order)];
    solve_river(h, sd, spr, rg, Opts::label(iters))
}

pub fn solve_river(h: &Hands, sd: &Showdown, spr: f32, rg: [Vec<f32>; 2], o: Opts) -> Sample {
    let sp = spec(spr, true);
    let t = Tree::build(&sp);
    let mut s = Solver::new(&t, Board { h, sd: Some(sd), eq: None, mass: None, net: None }, sp.stack, &rg[0], &rg[1]);
    s.run(o);
    s.eval_average();
    let v = [evs(h, s.cfv_at(0, 0), &rg[1]), evs(h, s.cfv_at(1, 0), &rg[0])];
    Sample { board: h.board.clone(), spr, r: rg, v }
}

impl Sample {
    pub fn write(&self, w: &mut impl std::io::Write) {
        let mut b = [0u8; 8];
        b[..self.board.len()].copy_from_slice(&self.board);
        let mut o: Vec<u8> = b.to_vec();
        o.extend(self.spr.to_le_bytes());
        for r in &self.r {
            let m = r.iter().cloned().fold(0.0, f32::max);
            for x in r { o.extend(to_f16(x / m).to_le_bytes()); }
        }
        for v in &self.v { for &x in v { o.extend(to_f16(x).to_le_bytes()); } }
        w.write_all(&o).unwrap();
    }
}


/// Turn or flop spot: one betting round, then the value net takes over.
pub fn solve_net(h: &Hands, eq: &[f32], net: &NetCtx, spr: f32, rg: [Vec<f32>; 2], o: Opts) -> Sample {
    let sp = spec(spr, false);
    let t = Tree::build(&sp);
    let mut s = Solver::new(&t, Board { h, sd: None, eq: Some(eq), mass: None, net: Some(net) }, sp.stack, &rg[0], &rg[1]);
    s.every = 1;
    s.run(o);
    s.eval_average();
    let v = [evs(h, s.cfv_at(0, 0), &rg[1]), evs(h, s.cfv_at(1, 0), &rg[0])];
    Sample { board: h.board.clone(), spr, r: rg, v }
}

// ---------------------------------------------------------------- self-play spots

pub struct State { pub r: [Vec<f32>; 2], pub pot: f32, pub stack: f32 } // ranges over 1326 combos, chips in big blinds

fn jitter(r: &mut Rng, s: &[Vec<f32>]) -> Vec<Vec<f32>> { s.iter().map(|v| v.iter().map(|x| x * (0.35 * r.normal()).exp()).collect()).collect() }

fn local(h: &Hands, v: &[f32]) -> Vec<f32> { let mut o: Vec<f32> = h.idx.iter().map(|&i| v[i as usize]).collect(); normalise(&mut o); o }

/// Pick a street-ending line. Lines are drawn by (probability)^0.5, so rare lines get studied too.
fn pick_leaf(r: &mut Rng, s: &Solver, h: &Hands, pre: Option<&PreNet>, pot0: f32, stack0: f32, unit: f32) -> Option<State> {
    let mut c = vec![];
    for (i, nd) in s.t.nodes.iter().enumerate() {
        if let Kind::Leaf { .. } = nd.kind {
            let (a, b): (f32, f32) = (s.reach_at(0, i).iter().sum(), s.reach_at(1, i).iter().sum());
            c.push((i, (a * b).max(0.0).sqrt() + 1e-4));
        }
    }
    let z: f32 = c.iter().map(|x| x.1).sum();
    if c.is_empty() { return None; }
    let mut u = r.f() * z;
    let mut k = c[c.len() - 1].0;
    for &(i, w) in &c { if u < w { k = i; break; } u -= w; }
    let bet = s.t.nodes[k].bets[0] as f32 * unit;
    let mut st = State { r: [vec![0.0; 1326], vec![0.0; 1326]], pot: pot0 + 2.0 * bet, stack: stack0 - bet };
    for p in 0..2 {
        // slight noise: the net should not only know its own exact habits
        let nz = 0.3 * r.f();
        let floor = s.reach_at(p, k).iter().cloned().fold(0.0, f32::max) * if pre.is_some() { 0.0003 } else { 0.003 } * r.f() * r.f();
        // class masses go back to combos (class size is folded in by dividing)
        let rc: Vec<f32> = match pre { Some(q) => { let one = q.to_classes(&vec![1.0; 1326]); q.spread(&s.reach_at(p, k).iter().zip(&one).map(|(a, b)| a / b).collect::<Vec<_>>()) } None => s.reach_at(p, k).to_vec() };
        for (j, &x) in rc.iter().enumerate() { st.r[p][h.idx[j] as usize] = (x + floor) * (nz * r.normal()).exp(); }
        normalise(&mut st.r[p]);
    }
    if st.stack < 0.02 * st.pot { None } else { Some(st) }
}

pub struct SelfOut { pub flop: Vec<Sample>, pub turn: Vec<Sample>, pub river: Vec<Sample>, pub flop_end: Vec<Sample>, pub turn_end: Vec<Sample>, pub pre_end: Vec<Sample> }

/// One flop's worth of self-play: 4 preflop lines -> 4 flop, 4*t turn and 4*t*v river solves,
/// always 4 situations per board (the layout the trainer expects).
pub fn self_play(r: &mut Rng, pre: &PreNet, flop: &Net, turn: &Net, iters: usize, turns: usize, rivers: usize) -> SelfOut {
    let mut o = SelfOut { flop: vec![], turn: vec![], river: vec![], flop_end: vec![], turn_end: vec![], pre_end: vec![] };
    let h0 = Hands::new(&[]);
    let bb = 100;
    let depth = if r.f() < 0.8 { 200.0 } else { 20.0 + 180.0 * r.f() };
    let u = vec![1.0 / 1326.0; 1326];
    let pre_sizes = jitter(r, &[vec![0.5, 0.75, 1.0], vec![1.0, 1.5], vec![0.8], vec![0.8]]);
    let sp = Spec { pot: 0, stack: (depth * bb as f32) as i32, bets: [bb, bb / 2], first: 1, min_bet: bb, river: false, sizes: pre_sizes, allin: true, history: vec![], max_raises: 5, guest: None, mid: None, narrow: None, shallow: f32::MAX };
    let t = Tree::build(&sp);
    let (ctx, hc) = (NetCtx::Preflop(pre), PreNet::hands169());
    let uc = pre.to_classes(&u);
    let mut s = Solver::new(&t, pre.board(&hc, &ctx), sp.stack, &uc, &uc);
    s.run(Opts::n(iters));
    s.eval_average();
    let empty = |b: &[u8], x: &State, n: usize, h: &Hands| Sample { board: b.to_vec(), spr: x.stack / x.pot, r: [local(h, &x.r[0]), local(h, &x.r[1])], v: [vec![0.0; n], vec![0.0; n]] };
    let mut st = vec![];
    for _ in 0..200 { if st.len() == 4 { break; } if let Some(x) = pick_leaf(r, &s, &h0, Some(pre), 0.0, depth, 1.0 / bb as f32) { st.push(x); } }
    if st.len() < 4 { return o; }
    for x in &st { o.pre_end.push(empty(&[], x, 1326, &h0)); }
    let mut fb = r.deal(3, &[]);
    crate::feat::canonical(&mut fb);
    street(r, &fb, st, flop, turn, iters, turns, rivers, &mut o, &empty);
    o
}

#[allow(clippy::too_many_arguments)]
fn street(r: &mut Rng, board: &[u8], st: Vec<State>, flop: &Net, turn: &Net, iters: usize, turns: usize, rivers: usize, o: &mut SelfOut, empty: &dyn Fn(&[u8], &State, usize, &Hands) -> Sample) {
    let h = Hands::new(board);
    if board.len() == 5 {
        let sd = Showdown::new(&h);
        for x in &st { o.river.push(solve_river(&h, &sd, x.stack / x.pot, [local(&h, &x.r[0]), local(&h, &x.r[1])], Opts::label(iters))); }
        return;
    }
    let eq = equity_matrix(&h);
    let ctx = NetCtx::Board(if board.len() == 3 { flop } else { turn }.bind(&h));
    let fan = if board.len() == 3 { turns } else { rivers };
    let mut next: Vec<Vec<State>> = (0..fan).map(|_| vec![]).collect();
    let mut ends = vec![];
    for x in &st {
        let mut sp = spec(x.stack / x.pot, false);
        // training targets keep the standard tree; the line choice below comes from the same solve
        sp.min_bet = 500;
        let t = Tree::build(&sp);
        let (r0, r1) = (local(&h, &x.r[0]), local(&h, &x.r[1]));
        let mut s = Solver::new(&t, Board { h: &h, sd: None, eq: Some(&eq), mass: None, net: Some(&ctx) }, sp.stack, &r0, &r1);
        s.every = 1;
        s.run(Opts::n(iters));
        s.eval_average();
        let v = [evs(&h, s.cfv_at(0, 0), &r1), evs(&h, s.cfv_at(1, 0), &r0)];
        let smp = Sample { board: board.to_vec(), spr: x.stack / x.pot, r: [r0.clone(), r1.clone()], v };
        if board.len() == 3 { o.flop.push(smp) } else { o.turn.push(smp) }
        let unit = x.pot / sp.pot as f32;
        for nx in next.iter_mut() {
            for _ in 0..20 { if let Some(y) = pick_leaf(r, &s, &h, None, x.pot, x.stack, unit) { nx.push(y); break; } }
        }
    }
    for nx in next {
        if nx.len() < 4 { continue; }
        for y in &nx { ends.push(empty(board, y, h.n, &h)); }
        let mut b = board.to_vec();
        b.extend(r.deal(1, board));
        street(r, &b, nx, flop, turn, iters, turns, rivers, o, empty);
    }
    if board.len() == 3 { o.flop_end.extend(ends) } else { o.turn_end.extend(ends) }
}
