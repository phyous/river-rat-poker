// Replays match logs and scores the opponent model: must agree with train/oppmodel.py.  oppcheck model.rrn log.jsonl [max hands]
use engine::{cards::*, opp::*, tree::*};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let m = OppModel::load(&std::fs::read(&a[1]).unwrap());
    let fld = |j: &str, k: &str| { let p = j.find(&format!("\"{k}\":")).unwrap() + k.len() + 3; let r = j[p..].trim_start_matches([' ', '"']); r[..r.find([',', '"', '}']).unwrap()].to_string() };
    let cards = |s: &str| (0..s.len() / 2).map(|i| parse_card(&s[2 * i..2 * i + 2]).unwrap()).collect::<Vec<u8>>();
    let (mut tot, mut n) = (0f64, 0);
    for l in std::fs::read_to_string(&a[2]).unwrap().lines().take(a[3].parse().unwrap()) {
        let (opp, bot, board, act) = (1 - fld(l, "pos").parse::<usize>().unwrap(), cards(&fld(l, "bot")), cards(&fld(l, "board")), fld(l, "action"));
        let (mut pot, mut stack, mut past) = (0, 20000, vec![]);
        for (s, seg) in act.split('/').enumerate() {
            let mut hist = vec![];
            let b = seg.as_bytes();
            let mut i = 0;
            while i < b.len() { hist.push(match b[i] { b'f' => Act::Fold, b'b' => { let j = (i + 1..b.len()).find(|&j| !b[j].is_ascii_digit()).unwrap_or(b.len()); let v = seg[i + 1..j].parse().unwrap(); i = j - 1; Act::Bet(v) } _ => Act::Call }); i += 1; }
            if hist.is_empty() { break; }
            let h = Hands::new(&board[..[0, 3, 4, 5][s]]);
            let sz = vec![vec![0.35, 0.5, 0.75, 1.0, 1.4, 2.0]];
            let sp = Spec { pot, stack, bets: if s == 0 { [100, 50] } else { [0, 0] }, first: if s == 0 { 1 } else { 0 }, min_bet: 100, river: s == 3, sizes: sz, allin: true, history: hist.clone(), max_raises: 2, guest: None, mid: None, narrow: None, shallow: f32::MAX };
            let t = Tree::build(&sp);
            let pol = m.policies(&h, &t, &sp, s, opp, &past);
            let me = h.c.iter().position(|&c| combo_index(c.0, c.1) == combo_index(bot[0], bot[1])).unwrap();
            let mut node = 0;
            let (mut pb, mut bets) = (Past { bets: [0, 0], last: -1 }, sp.bets);
            for (k, x) in hist.iter().enumerate() {
                let p = if s == 0 { 1 - k % 2 } else { k % 2 };
                let Kind::Act { first, n: na, .. } = t.nodes[node].kind else { panic!() };
                let j = (0..na as usize).find(|&j| t.nodes[first as usize + j].act == *x).unwrap();
                if p == opp { let st = &pol.iter().find(|q| q.0 == node).unwrap().1; tot -= (st[j * h.n + me].max(1e-9) as f64).ln(); n += 1; if std::env::var("DBG").is_ok() { println!("{x:?} street {s} p={:.4}", st[j * h.n + me]); } }
                match x { Act::Bet(v) => { pb.bets[p] += 1; pb.last = p as i8; bets[p] = *v; } Act::Call => bets[p] = bets[1 - p], _ => {} }
                node = first as usize + j;
            }
            past.push(pb);
            pot += bets[0] + bets[1];
            stack -= bets[0].max(bets[1]);
            if stack <= 0 { break; }
        }
    }
    println!("rust: {n} decisions, mean log-loss {:.4}", tot / n as f64);
}
