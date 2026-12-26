//! Random but plausible ranges for training spots.
use crate::cards::*;

fn split(r: &mut Rng, out: &mut [f32], order: &[u16], p: f32) {
    // DeepStack's recursive split: random mass to the weaker and stronger halves
    if order.is_empty() { return; }
    if order.len() == 1 { out[order[0] as usize] = p; return; }
    let m = order.len() / 2;
    let q = p * r.f();
    split(r, out, &order[..m], q);
    split(r, out, &order[m..], p - q);
}

/// Weight per starting hand, shaped like a preflop range (looseness, suitedness, pairs, connectors).
fn preflopish(r: &mut Rng, h: &Hands, out: &mut [f32]) {
    let w: [f32; 5] = [0.6 + 0.6 * r.f(), 0.2 + 0.6 * r.f(), 3.0 * r.f(), 4.0 + 6.0 * r.f(), 0.6 * r.f()];
    let mut cls = [0f32; 169];
    let noise = 1.5 * r.f();
    let score = |a: usize, b: usize, s: bool, e: f32| {
        // a >= b ranks
        let gap = (a - b) as f32;
        w[0] * a as f32 + w[1] * b as f32 + if s { w[2] } else { 0.0 } + if a == b { w[3] } else { -w[4] * gap.min(5.0) } + e
    };
    let mut all: Vec<f32> = vec![];
    for a in 0..13 { for b in 0..13 {
        let v = score(a.max(b), a.min(b), a > b, noise * r.normal());
        cls[a * 13 + b] = v;
        all.push(v);
    }}
    all.sort_by(|x, y| x.total_cmp(y));
    let lo = all[(r.f() * 150.0) as usize];
    let temp = 0.15 + 1.5 * r.f() * r.f();
    // sometimes the top of the range is missing too (it would have raised)
    let cap = if r.f() < 0.4 { all[(100.0 + r.f() * 68.0) as usize] } else { 1e9 };
    let capw = r.f() * 0.5;
    for (i, &(x, y)) in h.c.iter().enumerate() {
        let (a, b) = ((y >> 2) as usize, (x >> 2) as usize); // y > x so a >= b
        let v = if a != b && (x & 3) == (y & 3) { cls[a * 13 + b] } else { cls[b * 13 + a] };
        let mut p = 1.0 / (1.0 + (-(v - lo) / temp).exp());
        if v > cap { p *= capw; }
        out[i] = p;
    }
}

/// Weight as a random piecewise-linear function of current strength (value, bluff-catcher, polar...).
fn shape(r: &mut Rng, order: &[u16], out: &mut [f32]) {
    let k = 2 + r.below(7);
    let sharp = 1.0 + 3.0 * r.f();
    let mut kn: Vec<(f32, f32)> = (0..k).map(|_| (r.f(), r.f().powf(sharp))).collect();
    kn.push((0.0, r.f().powf(sharp)));
    kn.push((1.0, r.f().powf(sharp)));
    kn.sort_by(|a, b| a.0.total_cmp(&b.0));
    let nz = 0.6 * r.f();
    let mut j = 0;
    for (i, &h) in order.iter().enumerate() {
        let x = i as f32 / (order.len() - 1) as f32;
        while j + 2 < kn.len() && kn[j + 1].0 < x { j += 1; }
        let (a, b) = (kn[j], kn[j + 1]);
        let t = ((x - a.0) / (b.0 - a.0).max(1e-6)).clamp(0.0, 1.0);
        out[h as usize] *= (a.1 + t * (b.1 - a.1)) * (nz * r.normal()).exp();
    }
}

/// `order`: local hand indices from weakest to strongest. Result sums to 1.
pub fn random_range(r: &mut Rng, h: &Hands, order: &[u16]) -> Vec<f32> {
    let mut v = vec![1f32; h.n];
    let u = r.f();
    if u < 0.25 {
        split(r, &mut v, order, 1.0);
    } else if u < 0.9 {
        preflopish(r, h, &mut v);
        if r.f() < 0.85 { shape(r, order, &mut v); }
    } else {
        shape(r, order, &mut v);
    }
    if r.f() < 0.5 {
        let m = v.iter().cloned().fold(0.0, f32::max) * 0.002 * r.f();
        for x in &mut v { *x += m; }
    }
    normalise(&mut v);
    v
}

pub fn normalise(v: &mut [f32]) {
    let s: f32 = v.iter().sum();
    if s > 0.0 { for x in v { *x /= s; } } else { let n = v.len() as f32; v.fill(1.0 / n); }
}

/// Stack-to-pot ratio seen in 200bb (or shallower) heads-up pots, log-uniform in the pot size.
pub fn random_spr(r: &mut Rng) -> f32 {
    let stack = if r.f() < 0.8 { 200.0 } else { 20.0 + 180.0 * r.f() };
    let pot = 2.0 * (stack * 0.97f32).powf(r.f());
    ((stack - pot / 2.0) / pot).max(0.02)
}

pub fn to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 112;
    let m = b & 0x7fffff;
    if e >= 31 { return s | 0x7bff; }
    if e <= 0 {
        if e < -10 { return s; }
        let m = (m | 0x800000) >> (1 - e);
        return s | ((m + 0x1000) >> 13) as u16;
    }
    let v = ((e as u32) << 10) | (m >> 13);
    s | (v + ((m >> 12) & 1)).min(0x7bff) as u16
}

/// Hands from weakest to strongest: by showdown rank on the river, else by a quick all-in equity estimate.
pub fn strength_order(h: &Hands) -> Vec<u16> {
    let nb = h.board.len();
    let mut score = vec![0f32; h.n];
    if nb == 0 {
        // rough preflop strength; only the ordering matters
        for (i, &(x, y)) in h.c.iter().enumerate() {
            let (a, b) = ((y >> 2) as f32, (x >> 2) as f32);
            score[i] = if a == b { 14.0 + 2.2 * a } else { a + 0.55 * b + if x & 3 == y & 3 { 1.6 } else { 0.0 } - 0.12 * (a - b) } + 1e-3 * (x & 3) as f32;
        }
    } else {
        let base = mask(&h.board);
        let mut r = Rng::new(base ^ 0x55);
        let runs = if nb == 5 { 1 } else { 40 };
        for _ in 0..runs {
            let ex = mask(&r.deal(5 - nb, &h.board));
            for (i, &(x, y)) in h.c.iter().enumerate() {
                let m = bit(x) | bit(y);
                // category plus a fraction for the kickers keeps the average meaningful
                let e = eval(base | ex | m);
                score[i] += (e >> 20) as f32 * 2.0 + (e & 0xfffff) as f32 / 1e6;
            }
        }
    }
    let mut o: Vec<u16> = (0..h.n as u16).collect();
    o.sort_by(|&a, &b| score[a as usize].total_cmp(&score[b as usize]));
    o
}
