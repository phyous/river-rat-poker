//! Browser API: a few C functions over linear memory. One hand at a time, one thread.
use crate::{bot::*, cards::*, net::*, score::feed, tree::*};
use std::fmt::Write;

struct App { pre: Option<PreNet>, flop: Option<Net>, turn: Option<Net>, nets: Option<&'static Nets>, sh: Option<&'static Shared>, cfg: &'static Cfg, hand: Option<Hand<'static>>, seen: String, rng: Rng, out: String }
static mut APP: Option<App> = None;

#[allow(static_mut_refs)]
fn app() -> &'static mut App {
    unsafe { APP.get_or_insert_with(|| App { pre: None, flop: None, turn: None, nets: None, sh: None, cfg: Box::leak(Box::new(cfg(1))), hand: None, seen: String::new(), rng: Rng::new(1), out: String::new() }) }
}

/// Smaller trees than the evaluation setup, so a phone answers in a second or two. level 0 = fast, 1 = normal, 2 = deep.
fn cfg(level: u32) -> Cfg {
    let post = match level {
        0 => vec![vec![0.5, 1.0], vec![0.75], vec![1.0]],
        1 => vec![vec![0.33, 0.75, 1.5], vec![0.75], vec![1.0]],
        _ => vec![vec![0.33, 0.66, 1.0, 1.75], vec![0.5, 1.0], vec![1.0]],
    };
    let river = match level { 0 => vec![vec![0.5, 1.0], vec![1.0], vec![1.0]], _ => vec![vec![0.33, 0.66, 1.0, 1.75], vec![0.5, 1.0], vec![1.0]] };
    Cfg {
        sizes: [vec![vec![0.5, 0.75], vec![1.0, 1.5], vec![0.8], vec![0.8]], post.clone(), post, river],
        iters: match level { 0 => [200, 100, 110, 150], 1 => [500, 170, 200, 250], _ => [1200, 400, 400, 500] },
        max_raises: [5, 3, 3, 3],
        purify: 0.0,
        // rare plays before the flop protect the common ones
        purify_pre: 0.0,
        every: 1,
        every_pre: 1,
        safe: 0.0,
        narrow: [false; 2],
        // never rule a hand out for good: people do not play like the solver
        broad: 0.2,
        trust: 1.0,
        guest: Some(vec![0.333, 0.667, 1.0, 1.5]), // the table's bet buttons
    }
}

#[no_mangle]
pub extern "C" fn alloc(n: usize) -> *mut u8 { let mut v = Vec::<u8>::with_capacity(n); let p = v.as_mut_ptr(); std::mem::forget(v); p }
#[no_mangle]
pub unsafe extern "C" fn dealloc(p: *mut u8, n: usize) { drop(Vec::from_raw_parts(p, 0, n)); }

/// kind 0 preflop, 1 flop, 2 turn. Takes ownership of nothing; free the buffer afterwards.
#[no_mangle]
pub unsafe extern "C" fn net_load(kind: u32, p: *const u8, n: usize) {
    let b = std::slice::from_raw_parts(p, n);
    let a = app();
    match kind { 0 => a.pre = Some(PreNet::load(b)), 1 => a.flop = Some(Net::load(b)), _ => a.turn = Some(Net::load(b)) }
}
#[no_mangle]
pub extern "C" fn ready(level: u32, seed: u32) {
    let a = app();
    let n: &'static Nets = Box::leak(Box::new(Nets { pre: a.pre.take().unwrap(), flop: a.flop.take().unwrap(), turn: a.turn.take().unwrap(), start: None }));
    a.nets = Some(n);
    a.sh = Some(Box::leak(Box::new(Shared::new(n))));
    a.cfg = Box::leak(Box::new(cfg(level)));
    a.rng = Rng::new(seed as u64);
}
/// Change how hard to think, once the device's speed is known.
#[no_mangle]
pub extern "C" fn set_level(level: u32) { app().cfg = Box::leak(Box::new(cfg(level))); }
/// me: 0 big blind, 1 button
#[no_mangle]
pub extern "C" fn hand_new(me: u32, c0: u32, c1: u32, stack: i32, sb: i32, bb: i32) {
    let a = app();
    a.hand = Some(Hand::new(a.nets.unwrap(), a.cfg, me as usize, (c0 as u8, c1 as u8), stack, sb, bb));
    #[cfg(feature = "population")]
    {
        assert_eq!((stack, sb, bb), (20000, 50, 100));
        a.hand.as_mut().unwrap().population = true;
    }
    a.seen.clear();
}
/// Catch up and solve the street while the person is still thinking.
#[no_mangle]
pub unsafe extern "C" fn ponder(s: *const u8, sl: usize, b: *const u8, bl: usize) {
    let act = std::str::from_utf8(std::slice::from_raw_parts(s, sl)).unwrap();
    let board = std::slice::from_raw_parts(b, bl);
    if bl < 3 { return; }
    let a = app();
    let h = a.hand.as_mut().unwrap();
    feed(h, a.sh.unwrap(), act, &mut a.seen, board);
    h.ponder(a.sh.unwrap());
}

/// Feed the full action string (Slumbot notation) and the board so far, then decide.
/// Returns the length of a JSON reply; read it at out_ptr().
#[no_mangle]
pub unsafe extern "C" fn decide(s: *const u8, sl: usize, b: *const u8, bl: usize) -> usize {
    let a = app();
    let act = std::str::from_utf8(std::slice::from_raw_parts(s, sl)).unwrap();
    let board = std::slice::from_raw_parts(b, bl);
    let h = a.hand.as_mut().unwrap();
    feed(h, a.sh.unwrap(), act, &mut a.seen, board);
    let facing = match h.hist.last() { Some(Act::Bet(_)) => true, None => h.street == 0, _ => false };
    let mv = h.act(a.sh.unwrap(), &mut a.rng);
    let name = |x: &Act| match x { Act::Fold => "f".to_string(), Act::Call => if facing { "c".into() } else { "k".into() }, Act::Bet(x) => format!("b{x}") };
    a.seen.push_str(&name(&mv));
    let d = h.decisions.last().unwrap();
    a.out.clear();
    write!(a.out, "{{\"move\":\"{}\",\"options\":[", name(&mv)).unwrap();
    for (i, x) in d.acts.iter().enumerate() {
        write!(a.out, "{}{{\"a\":\"{}\",\"p\":{:.4},\"ev\":{:.1}}}", if i > 0 { "," } else { "" }, name(x), d.probs[i], if d.evs[i].is_finite() { d.evs[i] } else { 0.0 }).unwrap();
    }
    a.out.push_str("]}");
    a.out.len()
}
#[no_mangle]
pub extern "C" fn out_ptr() -> *const u8 { app().out.as_ptr() }
/// Solve the opening position ahead of the first hand.
#[no_mangle]
pub extern "C" fn warm() { let a = app(); let mut h = Hand::new(a.nets.unwrap(), a.cfg, 1, (0, 5), 20000, 50, 100); h.act(a.sh.unwrap(), &mut Rng::new(1)); }

// ---------------------------------------------------------------- 3 to 6 players
use crate::{multi::*, pre6::Table};
struct Ring { tables: Vec<&'static Table>, brain: Option<Brain<'static>>, seen: usize }
static mut RING: Ring = Ring { tables: vec![], brain: None, seen: 0 };
#[allow(static_mut_refs)]
fn ring() -> &'static mut Ring { unsafe { &mut RING } }

/// Add a preflop table for one stack depth; the hand uses whichever depth is closest.
#[no_mangle]
pub unsafe extern "C" fn table_load(p: *const u8, n: usize) { ring().tables.push(Box::leak(Box::new(Table::load(std::slice::from_raw_parts(p, n))))); }
/// `stacks`: chips each seat starts the hand with, in preflop order.
#[no_mangle]
pub unsafe extern "C" fn table_new(stacks: *const i32, n: usize, sb: i32, bb: i32, level: u32) {
    let (a, r) = (app(), ring());
    let mc = match level { 0 => MultiCfg { iters: [24, 30, 60], fine: false }, 1 => MultiCfg { iters: [40, 50, 100], fine: false }, _ => MultiCfg { iters: [100, 120, 250], fine: true } };
    r.brain = Some(Brain::new(a.nets.unwrap(), a.cfg, a.sh.unwrap(), r.tables.clone(), mc, std::slice::from_raw_parts(stacks, n).to_vec(), sb, bb));
    r.seen = 0;
}
/// Catch up with the events (see Brain::sync), then choose for `seat` holding c0, c1. Same reply as `decide`.
#[no_mangle]
pub unsafe extern "C" fn table_decide(seat: u32, c0: u32, c1: u32, s: *const u8, sl: usize, b: *const u8, bl: usize) -> usize {
    let (a, r) = (app(), ring());
    let h = r.brain.as_mut().unwrap();
    h.sync(std::str::from_utf8(std::slice::from_raw_parts(s, sl)).unwrap(), &mut r.seen, std::slice::from_raw_parts(b, bl));
    let mv = h.choose(seat as usize, (c0 as u8, c1 as u8), &mut a.rng);
    let name = |x: &Act| match x { Act::Fold => "f".to_string(), Act::Call => "c".into(), Act::Bet(x) => format!("b{x}") };
    a.out.clear();
    write!(a.out, "{{\"move\":\"{}\",\"options\":[", name(&mv)).unwrap();
    for (i, (x, p)) in h.last.iter().enumerate() { write!(a.out, "{}{{\"a\":\"{}\",\"p\":{:.4}}}", if i > 0 { "," } else { "" }, name(x), p).unwrap(); }
    a.out.push_str("]}");
    a.out.len()
}
/// Catch up and solve the street for `seat` while the person is still thinking.
#[no_mangle]
pub unsafe extern "C" fn table_ponder(seat: u32, s: *const u8, sl: usize, b: *const u8, bl: usize) {
    let r = ring();
    let h = r.brain.as_mut().unwrap();
    h.sync(std::str::from_utf8(std::slice::from_raw_parts(s, sl)).unwrap(), &mut r.seen, std::slice::from_raw_parts(b, bl));
    h.ponder(seat as usize);
}
