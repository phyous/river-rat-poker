// Our own dice as an experiment. Replays logged hands and writes, for every decision we made, what we could have done, how likely each
// choice was against the hand the opponent really held, and how the hand ended (luck-adjusted). The opponent cannot see our cards, so given
// their hand and the betting, which choice came up is pure chance with known odds: if one kind of choice keeps ending better than the
// solver believed, that is the opponent's doing.      dice <nets-dir[:setting...]> <in.jsonl> <out.jsonl> [skip] [count]
use engine::{bot::*, cards::*, net::*, tree::Act};
use rayon::prelude::*;
use std::io::Write;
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
    let (skip, cnt) = (a.get(4).map(|x| x.parse().unwrap()).unwrap_or(0usize), a.get(5).map(|x| x.parse().unwrap()).unwrap_or(usize::MAX));
    let out = std::sync::Mutex::new(std::io::BufWriter::new(std::fs::File::create(&a[3]).unwrap()));
    let fld = |j: &str, k: &str| { let p = j.find(&format!("\"{k}\":")).unwrap() + k.len() + 3; let r = j[p..].trim_start_matches([' ', '"']); r[..r.find([',', '"', '}']).unwrap()].to_string() };
    let cards = |s: &str| (0..s.len() / 2).map(|i| parse_card(&s[2 * i..2 * i + 2]).unwrap()).collect::<Vec<u8>>();
    // the preflop alone says little and costs little; keep every hand so frequencies stay honest
    let lines: Vec<(usize, &str)> = txt.lines().filter(|l| l.ends_with('}')).enumerate().skip(skip).take(cnt).collect();
    let (done, lost) = (std::sync::atomic::AtomicUsize::new(0), std::sync::atomic::AtomicUsize::new(0));
    use std::sync::atomic::Ordering::Relaxed;
    lines.par_iter().for_each(|(id, l)| {
        let (me, hole, bot, board, act, adj) = (fld(l, "pos").parse::<usize>().unwrap(), cards(&fld(l, "hole")), cards(&fld(l, "bot")), cards(&fld(l, "board")), fld(l, "action"), fld(l, "adj").parse::<f64>().unwrap());
        if bot.len() != 2 { return; }
        let mut h = Hand::new(&nets, &cfg, me, (hole[0], hole[1]), 20000, 50, 100);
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
                if p == me {
                    let (pot, stack, raises) = (h.pot, h.stack, h.hist.iter().filter(|a| matches!(a, Act::Bet(_))).count());
                    if !h.replay(&sh, x) { lost.fetch_add(1, Relaxed); return; }
                    let d = h.decisions.last().unwrap();
                    // odds of each choice over every hand we could hold beside theirs
                    let mut w = vec![0f64; d.acts.len()];
                    for (c, &(u, v)) in combos().iter().enumerate() {
                        let r = d.range[c] as f64;
                        if r == 0.0 || u == bot[0] || u == bot[1] || v == bot[0] || v == bot[1] { continue; }
                        for (a, w) in w.iter_mut().enumerate() { *w += r * d.policy[a][c] as f64; }
                    }
                    let z: f64 = w.iter().sum();
                    let nm = |a: &Act| match a { Act::Fold => "f".to_string(), Act::Call => "c".into(), Act::Bet(x) => x.to_string() };
                    rows += &format!("{{\"id\":{id},\"s\":{s},\"pos\":{me},\"pot\":{pot},\"stack\":{stack},\"mine\":{},\"theirs\":{},\"raises\":{raises},\"acts\":[{}],\"odds\":[{}],\"held\":[{}],\"ch\":{},\"adj\":{adj:.1}}}\n",
                        bets[me], bets[1 - me], d.acts.iter().map(|a| format!("\"{}\"", nm(a))).collect::<Vec<_>>().join(","), w.iter().map(|x| format!("{:.4}", x / z.max(1e-12))).collect::<Vec<_>>().join(","),
                        d.probs.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(","), d.chosen);
                } else { h.opponent(x); }
                match x { Act::Bet(v) => bets[p] = v, Act::Call => bets[p] = bets[1 - p].max(bets[p]), _ => {} }
            }
        }
        out.lock().unwrap().write_all(rows.as_bytes()).unwrap();
        let d = done.fetch_add(1, Relaxed) + 1;
        if d % 500 == 0 { eprintln!("{d} hands, {} could not be replayed", lost.load(Relaxed)); }
    });
    out.lock().unwrap().flush().unwrap();
    println!("DONE {} hands, {} could not be replayed", done.load(Relaxed), lost.load(Relaxed));
}
