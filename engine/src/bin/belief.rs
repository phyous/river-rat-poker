// How well does the bot's picture of its opponent fit the cards the opponent really held? Replays logged Slumbot hands (cards shown every time).
//   belief <nets-dir[:setting...]> <in.jsonl> <count> [skip]     score: ln(weight on the real hand / weight if we knew nothing), per street reached
use engine::{bot::*, cards::*, net::*, tree::Act};
use rayon::prelude::*;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut it = a[1].split(':');
    let dir = it.next().unwrap();
    let rd = |n: &str| std::fs::read(format!("{dir}/{n}.rrn")).unwrap();
    let nets = Nets { pre: PreNet::load(&rd("pre")), flop: Net::load(&rd("flop")), turn: Net::load(&rd("turn")), start: None };
    let mut cfg = Cfg::default();
    for kv in it { cfg.set(kv); }
    let sh = Shared::new(&nets);
    let txt = std::fs::read_to_string(&a[2]).unwrap();
    let (cnt, skip) = (a[3].parse::<usize>().unwrap(), a.get(4).map(|x| x.parse().unwrap()).unwrap_or(0));
    let fld = |j: &str, k: &str| { let p = j.find(&format!("\"{k}\":")).unwrap() + k.len() + 3; let r = j[p..].trim_start_matches([' ', '"']); r[..r.find([',', '"', '}']).unwrap()].to_string() };
    let cards = |s: &str| (0..s.len() / 2).map(|i| parse_card(&s[2 * i..2 * i + 2]).unwrap()).collect::<Vec<u8>>();
    // hands that saw betting on the river come first in value: they test every street
    let lines: Vec<&str> = txt.lines().filter(|l| l.ends_with('}') && fld(l, "action").matches('/').count() == 3 && cards(&fld(l, "bot")).len() == 2).skip(skip).take(cnt).collect();
    let score = |h: &Hand, opp: usize, bot: &[u8]| -> f64 {
        let r = &h.range[opp];
        let (mut tot, mut k, mut w) = (0f64, 0f64, 0f64);
        for (i, &(x, y)) in combos().iter().enumerate() {
            if h.board.contains(&x) || h.board.contains(&y) || x == h.hole.0 || x == h.hole.1 || y == h.hole.0 || y == h.hole.1 { continue; }
            tot += r[i] as f64; k += 1.0;
            if (x, y) == (bot[0].min(bot[1]), bot[0].max(bot[1])) || (y, x) == (bot[0].min(bot[1]), bot[0].max(bot[1])) { w = r[i] as f64; }
        }
        // one part in a hundred of "anything" keeps a zero from being infinitely wrong
        (0.99 * w / tot * k + 0.01).ln()
    };
    let r: Vec<Vec<f64>> = lines.par_iter().filter_map(|l| {
        let (me, hole, bot, board, act) = (fld(l, "pos").parse::<usize>().unwrap(), cards(&fld(l, "hole")), cards(&fld(l, "bot")), cards(&fld(l, "board")), fld(l, "action"));
        let mut h = Hand::new(&nets, &cfg, me, (hole[0], hole[1]), 20000, 50, 100);
        let mut o = vec![];
        for (s, seg) in act.split('/').enumerate() {
            if h.all_in_called() { break; }
            if s > 0 { let k = h.board.len(); h.next_street(&sh, &board[k..if k == 0 { 3 } else { k + 1 }]); o.push(score(&h, 1 - me, &bot)); }
            if s == 3 { break; }
            let b = seg.as_bytes();
            let mut i = 0;
            while i < b.len() {
                let x = match b[i] { b'f' => Act::Fold, b'b' => { let j = (i + 1..b.len()).find(|&j| !b[j].is_ascii_digit()).unwrap_or(b.len()); let v = seg[i + 1..j].parse().unwrap(); i = j - 1; Act::Bet(v) } _ => Act::Call };
                i += 1;
                let p = if s == 0 { 1 - h.hist.len() % 2 } else { h.hist.len() % 2 };
                if p == me { if !h.replay(&sh, x) { return None; } } else { h.opponent(x); }
            }
        }
        Some(o)
    }).collect();
    print!("{:44} {} hands:", a[1], r.len());
    for (s, nm) in ["flop", "turn", "river"].iter().enumerate() {
        let v: Vec<f64> = r.iter().filter_map(|x| x.get(s)).cloned().collect();
        let m = v.iter().sum::<f64>() / v.len() as f64;
        let sd = (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        print!("  {nm} {m:+.3} ± {:.3} ({:.0}% nearly ruled out)", 1.96 * sd / (v.len() as f64).sqrt(), 100.0 * v.iter().filter(|x| **x < -3.0).count() as f64 / v.len() as f64);
    }
    println!();
    if let Ok(p) = std::env::var("OUT") { std::fs::write(p, r.iter().map(|x| x.iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join("\n")).unwrap(); }
}
