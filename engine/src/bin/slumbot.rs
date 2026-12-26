// Play Slumbot over its public API.  slumbot <nets-dir> <hands> <connections> <out.jsonl> [seed]
// HTTPS goes through evals/relay.py, one keep-alive connection per worker, so the engine needs no TLS stack.
use engine::{bot::*, cards::*, net::*, tree::*};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::{atomic::*, Mutex};

fn field<'a>(j: &'a str, k: &str) -> Option<&'a str> {
    let p = j.find(&format!("\"{k}\":"))? + k.len() + 3;
    let r = j[p..].trim_start();
    if r.starts_with('"') { let r = &r[1..]; Some(&r[..r.find('"')?]) } else if r.starts_with('[') { Some(&r[..r.find(']')? + 1]) } else { Some(r[..r.find(|c| c == ',' || c == '}')?].trim()) }
}
fn cards(s: &str) -> Vec<u8> { s.split('"').filter_map(parse_card).collect() }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (dir, hands, conns, out) = (&a[1], a[2].parse::<usize>().unwrap(), a[3].parse::<usize>().unwrap(), &a[4]);
    let seed: u64 = a.get(5).map(|x| x.parse().unwrap()).unwrap_or(1);
    let rd = |n: &str| std::fs::read(format!("{dir}/{n}.rrn")).unwrap();
    let nets = Nets { pre: PreNet::load(&rd("pre")), flop: Net::load(&rd("flop")), turn: Net::load(&rd("turn")), start: None };
    let mut cfg = Cfg::default();
    for kv in std::env::var("CFG").unwrap_or_default().split(':').filter(|x| !x.is_empty()) { cfg.set(kv); }
    let sh = Shared::new(&nets);
    // MODEL=file:trust turns on the opponent model
    let model = std::env::var("MODEL").ok().map(|v| { let (f, t) = v.split_once(':').unwrap(); (engine::opp::OppModel::load(&std::fs::read(f).unwrap()), t.parse::<f32>().unwrap()) });
    let judges = std::env::var("JUDGES").ok().map(|d| { let l = |n: &str| Net::load(&std::fs::read(format!("{d}/{n}.rrn")).unwrap()); engine::score::Judges { turn: l("t"), river: l("r") } });
    let file = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(out).unwrap());
    let (done, fin) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let tot = Mutex::new((0f64, 0f64, 0f64, 0f64)); // raw, raw^2, adjusted, adjusted^2
    let t0 = std::time::Instant::now();
    std::thread::scope(|sc| for w in 0..conns {
        let (nets, cfg, sh, judges, model, file, done, fin, tot) = (&nets, &cfg, &sh, &judges, &model, &file, &done, &fin, &tot);
        std::thread::Builder::new().stack_size(64 << 20).spawn_scoped(sc, move || {
            let mut ch = Command::new("python3").arg("evals/relay.py").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
            let mut tx = ch.stdin.take().unwrap();
            let mut rx = BufReader::new(ch.stdout.take().unwrap());
            let mut call = |path: &str, body: String| -> String { writeln!(tx, "{path} {body}").unwrap(); let mut l = String::new(); rx.read_line(&mut l).unwrap(); l };
            let mut rng = Rng::new(seed * 1000 + w as u64);
            let mut tok = String::new();
            while done.fetch_add(1, Ordering::Relaxed) < hands {
                let mut r = call("new_hand", if tok.is_empty() { "{}".into() } else { format!("{{\"token\":\"{tok}\"}}") });
                if let Some(t) = field(&r, "token") { tok = t.into(); }
                if field(&r, "error_msg").is_some() || field(&r, "action").is_none() { eprintln!("new_hand: {r}"); tok.clear(); std::thread::sleep(std::time::Duration::from_secs(5)); continue; }
                let me = field(&r, "client_pos").unwrap().parse::<usize>().unwrap(); // 0 = big blind, 1 = button
                let hole = cards(field(&r, "hole_cards").unwrap());
                let mut h = Hand::new(nets, cfg, me, (hole[0], hole[1]), 20000, 50, 100);
                h.model = model.as_ref().map(|m| (&m.0, m.1));
                let mut seen = String::new();
                let mut ok = true;
                while field(&r, "winnings").is_none() {
                    let act = field(&r, "action").unwrap().to_string();
                    let board = cards(field(&r, "board").unwrap());
                    feed(&mut h, sh, &act, &mut seen, &board);
                    let mv = h.act(sh, &mut rng);
                    let s = match mv { Act::Fold => "f".into(), Act::Call => if facing(&h) { "c".to_string() } else { "k".into() }, Act::Bet(x) => format!("b{x}") };
                    seen.push_str(&s);
                    r = call("act", format!("{{\"token\":\"{tok}\",\"incr\":\"{s}\"}}"));
                    if field(&r, "error_msg").is_some() || field(&r, "action").is_none() { eprintln!("act {act} + {s}: {r}"); tok.clear(); ok = false; break; }
                }
                if !ok { continue; }
                let win: f64 = field(&r, "winnings").unwrap().parse().unwrap();
                let act = field(&r, "action").unwrap().to_string();
                let board = cards(field(&r, "board").unwrap());
                let bot = field(&r, "bot_hole_cards").map(cards).unwrap_or_default();
                feed(&mut h, sh, &act, &mut seen, &board);
                let pt = if bot.len() == 2 { Some(engine::score::parts(&mut h, sh, (bot[0], bot[1]), win, judges.as_ref())) } else { None };
                let sc = pt.as_ref().map(|p| p.total()).unwrap_or(win);
                let extra = pt.map(|p| p.json()).unwrap_or_default();
                let base = field(&r, "baseline_winnings").unwrap_or("0").to_string();
                writeln!(file.lock().unwrap(), "{{\"pos\":{me},\"hole\":\"{}{}\",\"bot\":\"{}\",\"board\":\"{}\",\"action\":\"{act}\",\"win\":{win},\"adj\":{sc:.1},\"base\":{base}{extra}}}", card_str(hole[0]), card_str(hole[1]), bot.iter().map(|&c| card_str(c)).collect::<String>(), board.iter().map(|&c| card_str(c)).collect::<String>()).unwrap();
                let mut t = tot.lock().unwrap();
                t.0 += win; t.1 += win * win; t.2 += sc; t.3 += sc * sc;
                let n = (fin.fetch_add(1, Ordering::Relaxed) + 1) as f64;
                if n as usize % 100 == 0 {
                    let f = |s: f64, q: f64| (s / n, 1.96 * ((q / n - (s / n).powi(2)).max(0.0) / n).sqrt());
                    let (x, y) = (f(t.0, t.1), f(t.2, t.3));
                    println!("hands {n} raw {:+.1} ± {:.1} bb/100, adjusted {:+.1} ± {:.1} bb/100, {:.2} hands/s", x.0, x.1, y.0, y.1, n / t0.elapsed().as_secs_f64());
                }
            }
        }).unwrap();
    });
}

/// Am I facing a bet? (called after my action was pushed, so look at the history before it)
fn facing(h: &Hand) -> bool {
    let k = h.hist.len() - 1;
    if h.street == 0 { return !(k > 0 && h.hist[k - 1] == Act::Call); }
    k > 0 && matches!(h.hist[k - 1], Act::Bet(_))
}

/// Bring the hand up to date with the server's action string.
pub fn feed(h: &mut Hand, sh: &Shared, act: &str, seen: &mut String, board: &[u8]) { engine::score::feed(h, sh, act, seen, board) }
