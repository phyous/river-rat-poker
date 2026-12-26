// Does the end-of-turn net hide Slumbot's mistakes? Prices each turn decision Slumbot really made, with the cards it held, twice on the same
// hands: with the net at the end of the turn, and with every river solved exactly alongside.
//   turnprice <nets-dir[:setting...]> <in.jsonl> <count> <skip> <iters> <out>
use engine::{bot::*, cards::*, gen::*, joint::*, net::*, solver::*, terminal::*, tree::*};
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
    let (cnt, skip, iters) = (a[3].parse::<usize>().unwrap(), a[4].parse::<usize>().unwrap(), a[5].parse::<usize>().unwrap());
    let mut out = std::fs::OpenOptions::new().create(true).append(true).open(&a[6]).unwrap();
    let fld = |j: &str, k: &str| { let p = j.find(&format!("\"{k}\":")).unwrap() + k.len() + 3; let r = j[p..].trim_start_matches([' ', '"']); r[..r.find([',', '"', '}']).unwrap()].to_string() };
    let cards = |s: &str| (0..s.len() / 2).map(|i| parse_card(&s[2 * i..2 * i + 2]).unwrap()).collect::<Vec<u8>>();
    let parse = |seg: &str| { let b = seg.as_bytes(); let (mut i, mut v) = (0, vec![]); while i < b.len() { v.push(match b[i] { b'f' => Act::Fold, b'b' => { let j = (i + 1..b.len()).find(|&j| !b[j].is_ascii_digit()).unwrap_or(b.len()); let x = seg[i + 1..j].parse().unwrap(); i = j - 1; Act::Bet(x) } _ => Act::Call }); i += 1; } v };
    let (mut seen, mut sum) = (0usize, [0f64; 2]);
    // every hand counts, also those that end before the turn: the averages are per hand dealt
    for (li, l) in txt.lines().filter(|l| l.ends_with('}')).enumerate().skip(skip).take(cnt) {
        seen += 1;
        let (me, hole, bot, board, act) = (fld(l, "pos").parse::<usize>().unwrap(), cards(&fld(l, "hole")), cards(&fld(l, "bot")), cards(&fld(l, "board")), fld(l, "action"));
        let segs: Vec<Vec<Act>> = act.split('/').map(parse).collect();
        if segs.len() < 3 || segs[2].is_empty() || bot.len() != 2 { continue; }
        let mut h = Hand::new(&nets, &cfg, me, (hole[0], hole[1]), 20000, 50, 100);
        let mut ok = true;
        for s in 0..2 {
            if s > 0 { let k = h.board.len(); h.next_street(&sh, &board[k..3]); }
            for &x in &segs[s] { let p = if s == 0 { 1 - h.hist.len() % 2 } else { h.hist.len() % 2 }; if p == me { if !h.replay(&sh, x) { ok = false; break; } } else { h.opponent(x); } }
            if !ok || h.all_in_called() { ok = false; break; }
        }
        if !ok { continue; }
        h.next_street(&sh, &board[3..4]);
        if h.stack <= 0 { continue; }
        let hist = &segs[2];
        let sp = Spec { pot: h.pot, stack: h.stack, bets: [0, 0], first: 0, min_bet: 100, river: false, sizes: cfg.sizes[2].clone(), allin: true, history: hist.clone(), max_raises: cfg.max_raises[2], guest: None, mid: None, narrow: None, shallow: f32::MAX };
        let t = Tree::build(&sp);
        let hd = Hands::new(&h.board);
        let n = hd.n;
        let rg = [0, 1].map(|p| { let mut v: Vec<f32> = hd.idx.iter().map(|&i| h.range[p][i as usize]).collect(); engine::ranges::normalise(&mut v); v });
        let eq = equity_matrix(&hd);
        let opp = 1 - me;
        let Some(j) = hd.c.iter().position(|&c| combo_index(c.0, c.1) == combo_index(bot[0], bot[1])) else { continue };
        let rc = river_cards(&hd);
        let rt = river_trees(&t, &sp, &gen_sizes(), 3);
        let mut loss = [0f64; 2];
        for (w, loss) in loss.iter_mut().enumerate() {
            let o = Opts::label(iters);
            let exact = if w == 1 { Some(Joint::new(&rc, &rt, o)) } else { None };
            let ctx = match &exact { None => NetCtx::Board(nets.turn.bind(&hd)), Some(q) => NetCtx::Joint(q) };
            let mut s = Solver::new(&t, Board { h: &hd, sd: None, eq: Some(&eq), mass: None, net: Some(&ctx) }, sp.stack, &rg[0], &rg[1]);
            s.every = 1;
            s.run(o);
            if let Some(q) = &exact { q.finish(); }
            s.eval_average();
            let mut node = 0;
            for (i, &x) in hist.iter().enumerate() {
                let c = t.child(node, x).unwrap();
                if i % 2 == opp {
                    let (mut ri, mut ro) = (vec![0f32; n * 16], vec![0f32; n * 16]);
                    for q in 0..n { ri[q * 16] = s.reach_at(me, node)[q]; }
                    compat(&hd, &ri, &mut ro, 16);
                    let m = ro[j * 16];
                    if m > 1e-7 { *loss += ((s.cfv_at(opp, node)[j] - s.cfv_at(opp, c)[j]) * t.pot / m) as f64; }
                }
                node = c;
            }
        }
        for w in 0..2 { sum[w] += loss[w]; }
        writeln!(out, "{li} {:.2} {} {:.1} {:.1}", sp.stack as f32 / sp.pot as f32, h.pot, loss[0], loss[1]).unwrap();
        if li % 20 == 0 { println!("{seen} hands: turn mistakes by the net {:+.2}, exactly {:+.2} bb/100", sum[0] / seen as f64, sum[1] / seen as f64); }
    }
    println!("RESULT {seen} hands: turn mistakes by the net {:+.2}, exactly {:+.2} bb/100", sum[0] / seen as f64, sum[1] / seen as f64);
}
