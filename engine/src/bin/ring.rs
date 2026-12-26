// 3 to 6-player test: one River Rat against n-1 simple opponents.
//   ring <nets-dir> <table.bin>[,<table.bin>...] <players> <station|nit|maniac|random|mix> <hands> <seed>
// Every deck is played n times, with the bot in each seat in turn, so card luck largely cancels.
use engine::{bot::*, cards::*, multi::*, net::*, pre6::Table, tree::Act};
use rayon::prelude::*;

struct State { n: usize, pot: i32, stack: i32, bets: Vec<i32>, folded: Vec<bool>, turn: usize, left: usize, last: i32, board: Vec<u8> }

fn simple(kind: &str, st: &State, hole: (u8, u8), r: &mut Rng) -> Act {
    let top = *st.bets.iter().max().unwrap();
    let call = top - st.bets[st.turn];
    let pot = st.pot + st.bets.iter().sum::<i32>();
    let raise = |f: f32| Act::Bet((top + ((f * (pot + call) as f32) as i32).max(st.last)).min(st.stack));
    let can = st.stack > top;
    let s = if st.board.is_empty() { let (a, b) = ((hole.0 >> 2) as f32, (hole.1 >> 2) as f32); if a == b { 0.6 + a / 30.0 } else { (a + b) / 26.0 + if hole.0 & 3 == hole.1 & 3 { 0.05 } else { 0.0 } } }
        else { let c = eval(mask(&st.board) | bit(hole.0) | bit(hole.1)) >> 20; let b = if st.board.len() == 5 { eval(mask(&st.board)) >> 20 } else { 0 }; 0.25 + 0.3 * (c as f32 - b as f32) };
    let u = r.f();
    let a = match kind {
        "station" => if call > 0 && s < 0.35 && u < 0.5 { Act::Fold } else { Act::Call },
        "random" => if u < 0.33 { Act::Fold } else if can && u > 0.75 { raise(0.3 + 1.5 * r.f()) } else { Act::Call },
        "maniac" => if can && u < 0.4 { raise(1.0) } else if s < 0.4 && u > 0.6 { Act::Fold } else { Act::Call },
        _ => if s > 0.8 && can { raise(0.7) } else if s < 0.6 { Act::Fold } else { Act::Call }, // nit
    };
    if a == Act::Fold && call == 0 { Act::Call } else { a }
}

fn hand(x: &(Nets, Cfg, Shared, Vec<Table>), n: usize, me: usize, kind: &str, deck: &[u8], r: &mut Rng) -> f64 {
    let hole = |s: usize| (deck[2 * s], deck[2 * s + 1]);
    let kinds = ["station", "nit", "maniac", "random", "station"];
    let mut b = Brain::new(&x.0, &x.1, &x.2, x.3.iter().collect(), MultiCfg { iters: [40, 50, 100], fine: false }, vec![20000; n], 50, 100);
    let mut st = State { n, pot: 0, stack: 20000, bets: vec![0; n], folded: vec![false; n], turn: 0, left: n, last: 100, board: vec![] };
    st.bets[n - 2] = 50;
    st.bets[n - 1] = 100;
    let mut put = vec![0i32; n];
    loop {
        let s = st.turn;
        let a = if s == me { b.choose(me, hole(me), r) } else { simple(if kind == "mix" { kinds[(s + n - me - 1) % n] } else { kind }, &st, hole(s), r) };
        b.apply(s, a);
        let top = *st.bets.iter().max().unwrap();
        st.left -= 1;
        match a {
            Act::Fold => st.folded[s] = true,
            Act::Call => st.bets[s] = top,
            Act::Bet(v) => { assert!(v > top && v <= st.stack, "bet {v} over {top}"); st.last = (v - top).max(st.last); st.bets[s] = v; st.left = st.folded.iter().filter(|f| !**f).count() - 1; }
        }
        if s == me && a == Act::Fold { return -((put[me] + st.bets[me]) as f64); }
        let live: Vec<usize> = (0..n).filter(|&i| !st.folded[i]).collect();
        if live.len() == 1 { return (st.pot + st.bets.iter().sum::<i32>() - put[me] - st.bets[me]) as f64; }
        if st.left > 0 { loop { st.turn = (st.turn + 1) % n; if !st.folded[st.turn] { break; } } continue; }
        let top = *st.bets.iter().max().unwrap();
        for i in 0..n { put[i] += st.bets[i]; }
        st.pot += st.bets.iter().sum::<i32>();
        st.bets.fill(0);
        if top >= st.stack || st.board.len() == 5 {
            let m = mask(&deck[2 * n..2 * n + 5]);
            let v: Vec<u32> = live.iter().map(|&i| eval(m | bit(hole(i).0) | bit(hole(i).1))).collect();
            let best = *v.iter().max().unwrap();
            let w = v.iter().filter(|x| **x == best).count() as f64;
            let mine = v[live.iter().position(|&i| i == me).unwrap()] == best;
            return if mine { st.pot as f64 / w } else { 0.0 } - put[me] as f64;
        }
        st.stack -= top;
        st.last = 100;
        st.left = live.len();
        st.turn = *live.iter().min_by_key(|&&s| (s + 2) % st.n).unwrap();
        let k = st.board.len();
        let new = deck[2 * n + k..2 * n + if k == 0 { 3 } else { k + 1 }].to_vec();
        st.board.extend(&new);
        b.next_street(&new);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let rd = |n: &str| std::fs::read(format!("{}/{n}.rrn", a[1])).unwrap();
    let nets = Nets { pre: PreNet::load(&rd("pre")), flop: Net::load(&rd("flop")), turn: Net::load(&rd("turn")), start: None };
    let mut cfg = Cfg::default();
    cfg.set("tree=small");
    cfg.set("iters=0.5");
    let sh = Shared::new(&nets);
    let x = (nets, cfg, sh, a[2].split(',').map(|f| Table::load(&std::fs::read(f).unwrap())).collect::<Vec<_>>());
    let (n, h, seed): (usize, usize, u64) = (a[3].parse().unwrap(), a[5].parse().unwrap(), a[6].parse().unwrap());
    let t0 = std::time::Instant::now();
    let v: Vec<f64> = (0..h / n).into_par_iter().map(|i| {
        let mut r = Rng::new(seed.wrapping_mul(0x5851_F42D).wrapping_add(i as u64));
        let d = r.deal(2 * n + 5, &[]);
        (0..n).map(|s| {
            // same cards every time; the bot takes each seat (and so each hand) once
            hand(&x, n, s, &a[4], &d, &mut r)
        }).sum::<f64>() / n as f64
    }).collect();
    let m = v.iter().sum::<f64>() / v.len() as f64;
    let sd = (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64 / v.len() as f64).sqrt();
    println!("{n} players vs {}: {m:+.1} ± {:.1} bb/100 over {} hands, {:.1} hands/s", a[4], 1.96 * sd, v.len() * n, (v.len() * n) as f64 / t0.elapsed().as_secs_f64());
}
