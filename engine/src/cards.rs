//! Cards, two-card combos and a table-free 7-card evaluator.
//! Card = rank*4 + suit, rank 0 = deuce .. 12 = ace.

pub const NCOMBO: usize = 1326;

#[inline]
pub fn combo_index(a: u8, b: u8) -> usize {
    let (lo, hi) = if a < b { (a as usize, b as usize) } else { (b as usize, a as usize) };
    hi * (hi - 1) / 2 + lo
}

pub fn combos() -> &'static [(u8, u8)] {
    use std::sync::OnceLock;
    static C: OnceLock<Vec<(u8, u8)>> = OnceLock::new();
    C.get_or_init(|| {
        let mut v = Vec::with_capacity(NCOMBO);
        for hi in 1..52u8 {
            for lo in 0..hi {
                v.push((lo, hi));
            }
        }
        v
    })
}

/// Bit (suit*16 + rank).
#[inline(always)]
pub fn bit(c: u8) -> u64 {
    1u64 << ((c & 3) as u32 * 16 + (c >> 2) as u32)
}

pub fn mask(cards: &[u8]) -> u64 {
    cards.iter().fold(0, |m, &c| m | bit(c))
}

#[inline(always)]
fn straight_high(r: u32) -> u32 {
    // returns high-card rank+1 (wheel => 4), or 0
    let x = (r << 1) | (r >> 12); // ace low at bit 0; rank i at bit i+1
    let s = x & (x >> 1) & (x >> 2) & (x >> 3) & (x >> 4);
    if s == 0 { 0 } else { 31 - s.leading_zeros() + 4 }
}

#[inline(always)]
fn top(r: u32) -> u32 {
    31 - r.leading_zeros()
}

#[inline(always)]
fn top_n(mut r: u32, n: u32) -> u32 {
    let mut v = 0;
    for _ in 0..n {
        if r == 0 { v <<= 4; continue; }
        let t = top(r);
        v = (v << 4) | t;
        r &= !(1 << t);
    }
    v
}

/// Strength of the best 5-card hand among the cards in `m` (5 to 7 cards). Higher is better.
/// Top nibble (bits 20..24) is the category: 0 high card .. 8 straight flush.
#[inline]
pub fn eval(m: u64) -> u32 {
    let s = [(m & 0x1fff) as u32, ((m >> 16) & 0x1fff) as u32, ((m >> 32) & 0x1fff) as u32, ((m >> 48) & 0x1fff) as u32];
    let any = s[0] | s[1] | s[2] | s[3];
    let mut flush = 0u32;
    for &x in &s {
        if x.count_ones() >= 5 { flush = x; }
    }
    if flush != 0 {
        let h = straight_high(flush);
        if h != 0 { return (8 << 20) | h; }
    }
    let ab = s[0] & s[1];
    let cd = s[2] & s[3];
    let quads = ab & cd;
    let a_or = s[0] | s[1];
    let c_or = s[2] | s[3];
    let trips = (ab & c_or) | (cd & a_or);
    let pairs = ab | cd | (a_or & c_or);
    if quads != 0 {
        let q = top(quads);
        return (7 << 20) | (q << 4) | top(any & !(1 << q));
    }
    if trips != 0 {
        let t = top(trips);
        let rest = pairs & !(1 << t);
        if rest != 0 { return (6 << 20) | (t << 4) | top(rest); }
    }
    if flush != 0 { return (5 << 20) | top_n(flush, 5); }
    let h = straight_high(any);
    if h != 0 { return (4 << 20) | h; }
    if trips != 0 {
        let t = top(trips);
        return (3 << 20) | (t << 8) | top_n(any & !(1 << t), 2);
    }
    if pairs != 0 {
        let p = top(pairs);
        let rest = pairs & !(1 << p);
        if rest != 0 {
            let q = top(rest);
            return (2 << 20) | (p << 8) | (q << 4) | top(any & !(1 << p) & !(1 << q));
        }
        return (1 << 20) | (p << 12) | top_n(any & !(1 << p), 3);
    }
    top_n(any, 5)
}

/// The hands possible on a board, in a fixed local order.
#[derive(Clone)]
pub struct Hands {
    pub board: Vec<u8>,
    pub n: usize,
    pub c: Vec<(u8, u8)>,
    /// local index -> combo index
    pub idx: Vec<u16>,
}

impl Hands {
    /// Local order = increasing combo index.
    pub fn new(board: &[u8]) -> Self {
        let mut c = Vec::new();
        let mut idx = Vec::new();
        for (i, &(a, b)) in combos().iter().enumerate() {
            if !board.contains(&a) && !board.contains(&b) {
                c.push((a, b));
                idx.push(i as u16);
            }
        }
        Hands { board: board.to_vec(), n: c.len(), c, idx }
    }
}

pub fn parse_card(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    if b.len() != 2 { return None; }
    let r = "23456789TJQKA".find((b[0] as char).to_ascii_uppercase())?;
    let u = "cdhs".find((b[1] as char).to_ascii_lowercase())?;
    Some((r * 4 + u) as u8)
}

pub fn card_str(c: u8) -> String {
    format!("{}{}", b"23456789TJQKA"[(c >> 2) as usize] as char, b"cdhs"[(c & 3) as usize] as char)
}

/// Small fast RNG (xoshiro256++), so the engine has no dependencies in the browser.
#[derive(Clone)]
pub struct Rng([u64; 4]);
impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut s = [0; 4];
        for x in &mut s {
            z = z.wrapping_add(0x9E3779B97F4A7C15);
            let mut y = z;
            y = (y ^ (y >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            y = (y ^ (y >> 27)).wrapping_mul(0x94D049BB133111EB);
            *x = y ^ (y >> 31);
        }
        Rng(s)
    }
    #[inline]
    pub fn u64(&mut self) -> u64 {
        let s = &mut self.0;
        let r = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }
    #[inline]
    pub fn f(&mut self) -> f32 { (self.u64() >> 40) as f32 / (1u64 << 24) as f32 }
    #[inline]
    pub fn below(&mut self, n: usize) -> usize { (((self.u64() >> 32) * n as u64) >> 32) as usize }
    pub fn normal(&mut self) -> f32 {
        let u = (1.0 - self.f()).max(1e-9);
        (-2.0 * u.ln()).sqrt() * (6.2831853 * self.f()).cos()
    }
    pub fn deal(&mut self, n: usize, dead: &[u8]) -> Vec<u8> {
        let mut v: Vec<u8> = dead.to_vec();
        while v.len() < n + dead.len() {
            let c = self.below(52) as u8;
            if !v.contains(&c) { v.push(c); }
        }
        v.split_off(dead.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn five_card_frequencies() {
        let mut cnt = [0u32; 9];
        for a in 0..52u8 { for b in 0..a { for c in 0..b { for d in 0..c { for e in 0..d {
            cnt[(eval(mask(&[a, b, c, d, e])) >> 20) as usize] += 1;
        }}}}}
        assert_eq!(cnt, [1302540, 1098240, 123552, 54912, 10200, 5108, 3744, 624, 40]);
    }
    #[test]
    fn seven_is_best_of_five_subsets() {
        let mut r = Rng::new(1);
        for _ in 0..20000 {
            let h = r.deal(7, &[]);
            let mut best = 0;
            for i in 0..7 { for j in 0..i {
                let v: Vec<u8> = (0..7).filter(|&k| k != i && k != j).map(|k| h[k]).collect();
                best = best.max(eval(mask(&v)));
            }}
            assert_eq!(best, eval(mask(&h)));
        }
    }
}
