// Replay logged Slumbot hands with the nets that played them, and log every luck term separately.
//   JUDGES=dir rescore <nets-dir> <in.jsonl> <out.jsonl> [max]
use engine::{bot::*, cards::*, net::*, score, tree::Act};
use rayon::prelude::*;
use std::io::Write;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let rd = |d: &str, n: &str| std::fs::read(format!("{d}/{n}.rrn")).unwrap();
    let nets = Nets { pre: PreNet::load(&rd(&a[1], "pre")), flop: Net::load(&rd(&a[1], "flop")), turn: Net::load(&rd(&a[1], "turn")), start: None };
    let cfg = Cfg::default();
    let sh = Shared::new(&nets);
    let judges = std::env::var("JUDGES").ok().map(|d| score::Judges { turn: Net::load(&rd(&d, "t")), river: Net::load(&rd(&d, "r")) });
    let txt = std::fs::read_to_string(&a[2]).unwrap();
    let lines: Vec<&str> = txt.lines().take(a.get(4).map(|x| x.parse().unwrap()).unwrap_or(usize::MAX)).collect();
    let fld = |j: &str, k: &str| { let p = j.find(&format!("\"{k}\":")).unwrap() + k.len() + 3; let r = j[p..].trim_start_matches([' ', '"']); r[..r.find([',', '"', '}']).unwrap()].to_string() };
    let cards = |s: &str| (0..s.len() / 2).map(|i| parse_card(&s[2 * i..2 * i + 2]).unwrap()).collect::<Vec<u8>>();
    let out = std::sync::Mutex::new(std::io::BufWriter::new(std::fs::File::create(&a[3]).unwrap()));
    let bad = std::sync::atomic::AtomicUsize::new(0);
    lines.par_iter().for_each(|l| {
        let (me, hole, bot, board, act, win) = (fld(l, "pos").parse::<usize>().unwrap(), cards(&fld(l, "hole")), cards(&fld(l, "bot")), cards(&fld(l, "board")), fld(l, "action"), fld(l, "win").parse::<f64>().unwrap());
        if bot.len() != 2 { return; }
        let mut h = Hand::new(&nets, &cfg, me, (hole[0], hole[1]), 20000, 50, 100);
        for (s, seg) in act.split('/').enumerate() {
            if h.all_in_called() { break; }
            if s > 0 { let k = h.board.len(); h.next_street(&sh, &board[k..if k == 0 { 3 } else { k + 1 }]); }
            let b = seg.as_bytes();
            let mut i = 0;
            while i < b.len() {
                let x = match b[i] { b'f' => Act::Fold, b'b' => { let j = (i + 1..b.len()).find(|&j| !b[j].is_ascii_digit()).unwrap_or(b.len()); let v = seg[i + 1..j].parse().unwrap(); i = j - 1; Act::Bet(v) } _ => Act::Call };
                i += 1;
                let p = if s == 0 { 1 - h.hist.len() % 2 } else { h.hist.len() % 2 };
                if p == me { if !h.replay(&sh, x) { bad.fetch_add(1, std::sync::atomic::Ordering::Relaxed); return; } } else { h.opponent(x); }
            }
        }
        let p = score::parts(&mut h, &sh, (bot[0], bot[1]), win, judges.as_ref());
        writeln!(out.lock().unwrap(), "{}{}}}", &l[..l.len() - 1], p.json()).unwrap();
    });
    println!("{} hands, {} could not be replayed", lines.len(), bad.into_inner());
}
