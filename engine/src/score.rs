//! Unbiased, low-variance scoring of a finished hand (AIVAT-style), given the opponent's cards.
//!
//! The opponent never sees my cards, so everything they did is independent of which hand I held.
//! That allows: (1) averaging the result over every hand I could have held, weighted by the exact
//! policy I played; (2) subtracting terms whose expected value is zero whatever the opponent does:
//! luck of the deal, of each board card, and of my own dice.
use crate::{bot::*, cards::*, net::*, terminal::*, tree::*};

/// Bring `h` up to date with a Slumbot-style action string ("b200c/kb300..."); bets are street totals.
pub fn feed(h: &mut Hand, sh: &Shared, act: &str, seen: &mut String, board: &[u8]) {
    let b = act.as_bytes();
    let mut i = seen.len();
    while i < b.len() {
        match b[i] {
            b'/' => {
                if h.all_in_called() { break; }
                let k = h.board.len();
                let e = if k == 0 { 3 } else { k + 1 };
                h.next_street(sh, &board[k..e]);
            }
            b'f' => h.opponent(Act::Fold),
            b'k' | b'c' => h.opponent(Act::Call),
            b'b' => {
                let mut j = i + 1;
                while j < b.len() && b[j].is_ascii_digit() { j += 1; }
                h.opponent(Act::Bet(act[i + 1..j].parse().unwrap()));
                i = j - 1;
            }
            _ => panic!("action {act}"),
        }
        i += 1;
    }
    *seen = act.to_string();
}

fn clash(a: (u8, u8), b: (u8, u8)) -> bool { a.0 == b.0 || a.0 == b.1 || a.1 == b.0 || a.1 == b.1 }

/// Average win-lose of my range `w` (1326) against `o`, on a street context.
fn versus(h: &Hands, m: impl Fn(usize) -> f32, w: &[f32], o: (u8, u8)) -> f64 {
    let (mut s, mut z) = (0f64, 0f64);
    for (i, &c) in h.c.iter().enumerate() {
        let x = w[h.idx[i] as usize] as f64;
        if x == 0.0 || clash(c, o) { continue; }
        s += x * m(i) as f64;
        z += x;
    }
    if z > 0.0 { s / z } else { 0.0 }
}

/// Start-of-street nets, used only to judge how lucky a turn or river card was.
pub struct Judges { pub turn: Net, pub river: Net }

impl Judges {
    /// Opponent's EV in pots when they hold `o`, for every possible next card (NAN if impossible).
    /// `ranges` are both players' ranges before the card, [bb, button]; `opp` is the opponent's seat.
    fn next_card(&self, board: &[u8], ranges: &[Vec<f32>; 2], opp: usize, o: (u8, u8), spr: f32) -> [f32; 52] {
        let mut out = [f32::NAN; 52];
        for c in 0..52u8 {
            if board.contains(&c) || c == o.0 || c == o.1 { continue; }
            let mut b = board.to_vec();
            b.push(c);
            let h = Hands::new(&b);
            let n = h.n;
            let mut r = vec![0f32; n * 16];
            for (i, &j) in h.idx.iter().enumerate() { r[i * 16] = ranges[1][j as usize]; r[i * 16 + 1] = ranges[0][j as usize]; }
            let eq = equity_matrix(&h);
            let net = if b.len() == 4 { &self.turn } else { &self.river };
            let (mut v, mut m) = (vec![0f32; n * 16], vec![0f32; n * 16]);
            NetCtx::Board(net.bind(&h)).eval(&h, &eq, &r, &mut v, 16, &[1.0], &[spr], 0, &mut Default::default());
            compat(&h, &r, &mut m, 16);
            let i = h.c.iter().position(|&x| x == o).unwrap();
            out[c as usize] = v[i * 16 + opp] / m[i * 16 + opp].max(1e-9);
        }
        out
    }
}

impl StreetCtx {
    /// Win-minus-lose of one hand against a range, all in from here.
    pub fn versus(&self, hole: (u8, u8), range: &[f32]) -> f64 {
        let j = self.h.c.iter().position(|&c| combo_index(c.0, c.1) == combo_index(hole.0, hole.1)).unwrap();
        let o = (hole.0.min(hole.1), hole.0.max(hole.1));
        match &self.sd {
            Some(sd) => versus(&self.h, |i| (sd.strength[j] > sd.strength[i]) as i32 as f32 - (sd.strength[j] < sd.strength[i]) as i32 as f32, range, o),
            None => versus(&self.h, |i| self.eq[j * self.h.n + i], range, o),
        }
    }
}

pub struct Parts { /// where the hand really held falls in the claimed range, weakest 0 .. strongest 1 (river showdowns);
    /// uniform on average if and only if the claimed range is right
    pub rank: Option<f64>, pub win: f64, pub terminal: f64, pub deal: f64, pub cards: f64, pub dice: f64,
    /// the same luck terms street by street: flop, turn, river card; my dice preflop .. river
    pub card_by: [f64; 3], pub dice_by: [f64; 4],
    /// probability the line gave to the hand really held: 0 would mean the replay does not match what was played
    pub held: f64 }
impl Parts {
    /// extra log fields, starting with a comma
    pub fn json(&self) -> String { format!(",\"term\":{:.1},\"deal\":{:.1},\"card\":[{:.1},{:.1},{:.1}],\"dice\":[{:.1},{:.1},{:.1},{:.1}],\"rank\":{},\"held\":{:.4}", self.terminal, self.deal, self.card_by[0], self.card_by[1], self.card_by[2], self.dice_by[0], self.dice_by[1], self.dice_by[2], self.dice_by[3], self.rank.map(|r| format!("{r:.4}")).unwrap_or("null".into()), self.held) }
    /// The flop term uses plain all-in equity, which understates how much a flop is worth; replaying 3,881 hands
    /// showed it should count about double. Any fixed weight keeps the estimate unbiased.
    pub fn total(&self) -> f64 { self.terminal + self.deal + self.cards + self.card_by[0] + self.dice } }

/// `h` must be at the end of the hand (all actions fed).
pub fn parts(h: &mut Hand, sh: &Shared, o: (u8, u8), win: f64, judges: Option<&Judges>) -> Parts {
    let oi = combo_index(o.0, o.1);
    let mut p = Parts { rank: None, win, terminal: win, deal: 0.0, cards: 0.0, dice: 0.0, card_by: [0.0; 3], dice_by: [0.0; 4], held: h.decisions.iter().map(|d| d.probs[d.chosen] as f64).fold(1.0, f64::min) };
    // (1) showdowns: average over my range, and over the run-out if all in early
    if h.hist.last() != Some(&Act::Fold) {
        let w = h.my_range_now(sh);
        let stake = h.pot as f64 / 2.0 + h.street_bet() as f64;
        p.terminal = stake * h.range_equity(sh, h.street, &w, o);
        if let Some(sd) = &h.ctx.sd {
            let hs = &h.ctx.h;
            let me = hs.c.iter().position(|&c| combo_index(c.0, c.1) == combo_index(h.hole.0, h.hole.1)).unwrap();
            let (mut below, mut same, mut z) = (0f64, 0f64, 0f64);
            for (i, &c) in hs.c.iter().enumerate() {
                if clash(c, o) { continue; }
                let x = w[hs.idx[i] as usize] as f64;
                z += x;
                if sd.strength[i] < sd.strength[me] { below += x } else if sd.strength[i] == sd.strength[me] { same += x }
            }
            if z > 0.0 { p.rank = Some((below + 0.5 * same) / z); }
        }
    }
    // (2a) the deal: how good is the opponent's hand, compared with a random one
    let ev = &sh.root_ev(h)[1 - h.me];
    let mean: f64 = ev.iter().map(|&x| x as f64).sum::<f64>() / 1326.0;
    p.deal = ev[oi] as f64 - mean;
    // (2b) board cards, using all-in equity as the value function
    for k in 0..h.street {
        let before = &h.log_ranges[k][h.me];
        let pot = h.log_pots[k] as f64;
        let bd = &h.board[..k + 3];
        if let (Some(j), true) = (judges, k >= 1) {
            // turn and river cards: value every card that could have come, under the odds given their hand
            let o = if o.0 < o.1 { o } else { (o.1, o.0) };
            let behind = h.stack0 as f32 - h.log_pots[k] as f32 / 2.0;
            let ev = j.next_card(&h.board[..k + 2], &h.log_ranges[k], 1 - h.me, o, behind / h.log_pots[k] as f32);
            let mut p_card = [0f64; 52];
            let mut z = 0f64;
            for (i, &c) in combos().iter().enumerate() {
                let x = before[i] as f64;
                if x == 0.0 || clash(c, o) { continue; }
                z += x;
                for q in 0..52u8 { if q != c.0 && q != c.1 { p_card[q as usize] += x; } }
            }
            let left = (52 - (k + 2) - 4) as f64;
            let mean: f64 = (0..52).filter(|&q| !ev[q].is_nan()).map(|q| p_card[q] / z / left * ev[q] as f64).sum();
            if z > 0.0 && mean.is_finite() { p.card_by[k] = pot * (ev[h.board[k + 2] as usize] as f64 - mean); p.cards += p.card_by[k]; continue; }
        }
        let after: Vec<f32> = before.iter().zip(combos()).map(|(&x, c)| if bd.contains(&c.0) || bd.contains(&c.1) { 0.0 } else { x }).collect();
        p.card_by[k] = pot / 2.0 * (h.range_equity(sh, k, before, o) - h.range_equity(sh, k + 1, &after, o));
        p.cards += p.card_by[k];
    }
    // (2c) my own randomisation
    for d in &h.decisions {
        let (mut num, mut z) = (vec![0f64; d.acts.len()], 0f64);
        for (i, &c) in combos().iter().enumerate() {
            let x = d.range[i] as f64;
            if x == 0.0 || clash(c, o) { continue; }
            z += x;
            for (a, n) in num.iter_mut().enumerate() { *n += x * d.policy[a][i] as f64; }
        }
        if z > 0.0 { for (a, n) in num.iter().enumerate() { let t = -(d.opp_q[a][oi] as f64) * (n / z - (a == d.chosen) as i32 as f64); p.dice += t; p.dice_by[d.street] += t; } }
    }
    p
}

impl Hand<'_> {
    pub fn street_bet(&self) -> i32 {
        let mut b = if self.street == 0 { [self.blinds.1, self.blinds.0] } else { [0, 0] };
        let mut p = if self.street == 0 { 1 } else { 0 };
        for a in &self.hist {
            match a { Act::Bet(x) => b[p] = *x, Act::Call => b[p] = b[1 - p], _ => {} }
            p = 1 - p;
        }
        b[0].max(b[1])
    }
    pub fn all_in_called(&self) -> bool { self.stack == 0 || (self.street_bet() >= self.stack && self.hist.last() == Some(&Act::Call) && self.hist.len() > 1) }

    /// Win-lose of range `w` against hand `o` all in on street `k` (exact run-outs).
    pub fn range_equity(&self, sh: &Shared, k: usize, w: &[f32], o: (u8, u8)) -> f64 {
        let c = if k < self.past.len() { &self.past[k] } else { &self.ctx };
        let oi = combo_index(o.0, o.1);
        if k == 0 { return versus(&c.h, |i| sh.eq_pre[i * 1326 + oi], w, o); }
        let j = c.h.idx.iter().position(|&x| x as usize == oi).unwrap();
        if let Some(sd) = &c.sd {
            return versus(&c.h, |i| (sd.strength[i] > sd.strength[j]) as i32 as f32 - (sd.strength[i] < sd.strength[j]) as i32 as f32, w, o);
        }
        versus(&c.h, |i| c.eq[i * c.h.n + j], w, o)
    }
}
