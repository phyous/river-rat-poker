//! Per-hand input features for the value nets. Used by training (through the C API) and by play,
//! so both always see identical numbers.
use crate::cards::*;

pub const F: usize = 137;
const BINS: usize = 16;

/// Relabel suits so equivalent boards look the same: suits with the most/highest board cards first.
pub fn canon(board: &[u8]) -> [u8; 4] {
    let mut m = [(0u32, 0u8); 4];
    for s in 0..4u8 {
        let b = board.iter().filter(|&&c| c & 3 == s).fold(0u32, |a, &c| a | 1 << (c >> 2));
        m[s as usize] = ((b.count_ones() << 13) | b, s);
    }
    m.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut p = [0u8; 4];
    for (i, x) in m.iter().enumerate() { p[x.1 as usize] = i as u8; }
    p
}

/// Percentile (0..1, ties share their mean) of every hand on a full board; NAN if blocked.
fn percentiles(h: &Hands, extra: u64, base: u64, key: &mut Vec<u64>, out: &mut [f32]) {
    key.clear();
    out.fill(f32::NAN);
    for (i, &(a, b)) in h.c.iter().enumerate() {
        let m = bit(a) | bit(b);
        if m & extra == 0 { key.push(((eval(base | extra | m) as u64) << 16) | i as u64); }
    }
    key.sort_unstable();
    let n = key.len() as f32;
    let mut a = 0;
    while a < key.len() {
        let mut b = a;
        while b < key.len() && key[b] >> 16 == key[a] >> 16 { b += 1; }
        let p = (a + b) as f32 / 2.0 / n;
        for k in &key[a..b] { out[(k & 0xffff) as usize] = p; }
        a = b;
    }
}

pub fn features(h: &Hands, out: &mut [f32]) { feats(h, out, false) }
/// The same layout from a sample of run-outs: good enough for a behaviour model, about 15 times cheaper on the flop.
pub fn fast(h: &Hands, out: &mut [f32]) { feats(h, out, true) }
fn feats(h: &Hands, out: &mut [f32], quick: bool) {
    let n = h.n;
    assert_eq!(out.len(), n * F);
    out.fill(0.0);
    let p = canon(&h.board);
    let cc = |c: u8| ((c & !3) | p[(c & 3) as usize]) as usize;
    let nb = h.board.len();
    let base = mask(&h.board);
    let (mut key, mut pc) = (Vec::with_capacity(n), vec![0f32; n]);
    for (i, &(a, b)) in h.c.iter().enumerate() {
        let f = &mut out[i * F..(i + 1) * F];
        f[cc(a)] = 1.0;
        f[cc(b)] = 1.0;
        for &c in &h.board { f[52 + cc(c)] = 1.0; }
        f[104] = (a >> 2 == b >> 2) as u8 as f32;
        f[105] = (a & 3 == b & 3) as u8 as f32;
        f[106] = ((b >> 2) - (a >> 2)) as f32 / 12.0;
        let same = |c: u8| h.board.iter().filter(|&&x| x & 3 == c & 3).count() as f32 / 3.0;
        f[107] = same(b);
        f[108] = same(a);
        if nb >= 3 { f[109 + (eval(base | bit(a) | bit(b)) >> 20) as usize] = 1.0; }
    }
    if nb < 3 { return; }
    percentiles(h, 0, base, &mut key, &mut pc);
    for i in 0..n { out[i * F + 118] = pc[i]; }
    let deck: Vec<u8> = (0..52).filter(|c| !h.board.contains(c)).collect();
    let mut runs = vec![];
    match nb {
        5 => runs.push(0u64),
        4 => for &a in &deck { runs.push(bit(a)) },
        _ => for i in 0..deck.len() { for j in 0..i { runs.push(bit(deck[i]) | bit(deck[j])) } },
    }
    if quick && nb < 5 { let mut g = Rng::new(base.wrapping_mul(0x9E3779B97F4A7C15) >> 7); let k = if nb == 3 { 48 } else { 24 }; for i in 0..k.min(runs.len()) { let j = i + ((g.f() * (runs.len() - i) as f32) as usize).min(runs.len() - i - 1); runs.swap(i, j); } runs.truncate(k); }
    let mut cnt = vec![0f32; n];
    for &r in &runs {
        percentiles(h, r, base, &mut key, &mut pc);
        for i in 0..n {
            let x = pc[i];
            if x.is_nan() { continue; }
            cnt[i] += 1.0;
            let f = &mut out[i * F..(i + 1) * F];
            f[119] += x;
            f[120] += x * x;
            // soft histogram: linear interpolation between neighbouring bins
            let y = x * (BINS - 1) as f32;
            let k = (y as usize).min(BINS - 2);
            f[121 + k] += 1.0 - (y - k as f32);
            f[122 + k] += y - k as f32;
        }
    }
    for i in 0..n { for x in &mut out[i * F + 119..(i + 1) * F] { *x /= cnt[i].max(1.0); } }
}

/// Replace a board by its representative under suit relabelling, cards sorted.
pub fn canonical(b: &mut Vec<u8>) {
    let p = canon(b);
    for c in b.iter_mut() { *c = (*c & !3) | p[(*c & 3) as usize]; }
    b.sort();
}
