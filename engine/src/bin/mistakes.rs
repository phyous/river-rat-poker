// How much does Slumbot give away? Replays logged hands and prices every decision it made, with the cards it really held, by the bot's own solver.
// The total is what balanced play should win from it, by those values.   mistakes <nets-dir[:setting...]> <in.jsonl> <count> [skip]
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
    let lines: Vec<&str> = txt.lines().filter(|l| l.ends_with('}') && cards(&fld(l, "bot")).len() == 2).skip(skip).take(cnt).collect();
    let done = std::sync::atomic::AtomicUsize::new(0);
    // per hand: loss on each street, number of decisions priced, number that could not be
    // DETAIL=file: one row per decision: hand, street, their seat, pot before the bet, chips behind, what they face (share of pot; 0 = nothing), raises so far, their action, loss in chips
    let detail = std::env::var("DETAIL").ok().map(|p| std::sync::Mutex::new(std::io::BufWriter::new(std::fs::File::create(p).unwrap())));
    let r: Vec<[f64; 6]> = lines.par_iter().enumerate().filter_map(|(id, l)| {
        let (me, hole, bot, board, act) = (fld(l, "pos").parse::<usize>().unwrap(), cards(&fld(l, "hole")), cards(&fld(l, "bot")), cards(&fld(l, "board")), fld(l, "action"));
        let mut h = Hand::new(&nets, &cfg, me, (hole[0], hole[1]), 20000, 50, 100);
        let mut o = [0f64; 6];
        let mut rows = String::new();
        for (s, seg) in act.split('/').enumerate() {
            if h.all_in_called() { break; }
            if s > 0 { let k = h.board.len(); h.next_street(&sh, &board[k..if k == 0 { 3 } else { k + 1 }]); }
            let b = seg.as_bytes();
            let mut i = 0;
            let mut bets = if s == 0 { [100, 50] } else { [0, 0] };
            while i < b.len() {
                let x = match b[i] { b'f' => Act::Fold, b'b' => { let j = (i + 1..b.len()).find(|&j| !b[j].is_ascii_digit()).unwrap_or(b.len()); let v = seg[i + 1..j].parse().unwrap(); i = j - 1; Act::Bet(v) } _ => Act::Call };
                i += 1;
                let p = if s == 0 { 1 - h.hist.len() % 2 } else { h.hist.len() % 2 };
                if p == me { if !h.replay(&sh, x) { return None; } } else {
                    let (pot, stack, raises) = (h.pot, h.stack, h.hist.iter().filter(|a| matches!(a, Act::Bet(_))).count());
                    h.opponent(x);
                    match h.opponent_loss(&sh, (bot[0], bot[1])) {
                        Some(v) => {
                            o[s] += v; o[4] += 1.0;
                            let (me_, th) = (bets[me], bets[1 - me]);
                            let face = (me_ - th).max(0) as f64 / (pot + 2 * th).max(1) as f64;
                            rows += &format!("{} {s} {} {pot} {stack} {face:.3} {raises} {} {v:.1}\n", id + skip, 1 - me, match x { Act::Fold => -1.0, Act::Call => 0.0, Act::Bet(y) => (y - me_.max(th)) as f64 / (pot + 2 * me_.max(th)).max(1) as f64 });
                        }
                        None => o[5] += 1.0,
                    }
                }
                match x { Act::Bet(v) => bets[p] = v, Act::Call => bets[p] = bets[1 - p].max(bets[p]), _ => {} }
            }
        }
        if let Some(d) = &detail { use std::io::Write; d.lock().unwrap().write_all(rows.as_bytes()).unwrap(); }
        let d = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if d % 250 == 0 { eprintln!("{d} hands"); }
        Some(o)
    }).collect();
    let stat = |f: &dyn Fn(&[f64; 6]) -> f64| { let n = r.len() as f64; let m = r.iter().map(f).sum::<f64>() / n; (m, 1.96 * (r.iter().map(|x| (f(x) - m).powi(2)).sum::<f64>() / n / n).sqrt()) };
    println!("{} hands, {:.0} decisions priced, {:.0} not", r.len(), r.iter().map(|x| x[4]).sum::<f64>(), r.iter().map(|x| x[5]).sum::<f64>());
    for (s, nm) in ["preflop", "flop", "turn", "river"].iter().enumerate() { let (m, c) = stat(&|x| x[s]); println!("  {nm:8} {m:+7.2} ± {c:.2} bb/100"); }
    let (m, c) = stat(&|x| x[..4].iter().sum());
    println!("  total    {m:+7.2} ± {c:.2} bb/100");
    if let Ok(p) = std::env::var("OUT") { std::fs::write(p, r.iter().map(|x| x.iter().map(|v| format!("{v:.2}")).collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join("\n")).unwrap(); }
}
