//! Exact terminal payoffs for whole ranges at once.
//! Inputs/outputs are row-major [hand][column]; every column is one opponent range.
use crate::cards::*;

pub struct Showdown {
    /// hands sorted by strength: local indices
    pub order: Vec<u16>,
    /// end (exclusive, in `order`) of each equal-strength group
    pub groups: Vec<u32>,
    pub strength: Vec<u32>,
}

impl Showdown {
    pub fn new(h: &Hands) -> Self {
        debug_assert_eq!(h.board.len(), 5);
        let b = mask(&h.board);
        let strength: Vec<u32> = h.c.iter().map(|&(x, y)| eval(b | bit(x) | bit(y))).collect();
        let mut key: Vec<u64> = strength.iter().enumerate().map(|(i, &s)| ((s as u64) << 16) | i as u64).collect();
        key.sort_unstable();
        let order: Vec<u16> = key.iter().map(|&k| k as u16).collect();
        let mut groups = vec![];
        for i in 0..order.len() {
            if i + 1 == order.len() || key[i] >> 16 != key[i + 1] >> 16 { groups.push(i as u32 + 1); }
        }
        Showdown { order, groups, strength }
    }
}

const W: usize = 16;

#[inline(always)]
fn row(r: &[f32], i: usize, k: usize, c: usize) -> &[f32; W] {
    r[i * k + c..i * k + c + W].try_into().unwrap()
}

#[inline(always)]
fn row_mut(r: &mut [f32], i: usize, k: usize, c: usize) -> &mut [f32; W] {
    (&mut r[i * k + c..i * k + c + W]).try_into().unwrap()
}
#[inline(always)]
fn add(a: &mut [f32; W], b: &[f32; W]) { for j in 0..W { a[j] += b[j]; } }

/// out[h][c] = P(h beats o) - P(h loses to o) mass under range column c. `k` must be a multiple of 16.
///
/// One ascending pass: with L = mass weaker, E = mass equal, T = total (all card-compatible),
/// win - lose = 2L + E - T, so a single sweep per group is enough.
pub fn showdown(h: &Hands, s: &Showdown, r: &[f32], out: &mut [f32], k: usize) {
    assert!(k % W == 0 && r.len() >= h.n * k && out.len() >= h.n * k);
    for c in (0..k).step_by(W) {
        let mut tot = [0f32; W];
        let mut cs = [[0f32; W]; 64];
        let mut a = 0usize;
        // out = L_before + L_after(group added, minus self) - T(+self); T is subtracted in the second loop
        for &e in &s.groups {
            let g = &s.order[a..e as usize];
            for &i in g {
                let (x, y) = h.c[i as usize];
                let (cx, cy) = (&cs[x as usize & 63], &cs[y as usize & 63]);
                let o = row_mut(out, i as usize, k, c);
                for j in 0..W { o[j] = tot[j] - cx[j] - cy[j]; }
            }
            for &i in g {
                let (x, y) = h.c[i as usize];
                let q = row(r, i as usize, k, c);
                add(&mut tot, q);
                add(&mut cs[x as usize & 63], q);
                add(&mut cs[y as usize & 63], q);
            }
            for &i in g {
                let (x, y) = h.c[i as usize];
                let (cx, cy) = (&cs[x as usize & 63], &cs[y as usize & 63]);
                let o = row_mut(out, i as usize, k, c);
                // the +self terms of "after" and of T cancel
                for j in 0..W { o[j] += tot[j] - cx[j] - cy[j]; }
            }
            a = e as usize;
        }
        for (i, &(x, y)) in h.c.iter().enumerate() {
            let (cx, cy) = (&cs[x as usize & 63], &cs[y as usize & 63]);
            let o = row_mut(out, i, k, c);
            for j in 0..W { o[j] -= tot[j] - cx[j] - cy[j]; }
        }
    }
}

/// out[h][c] = total mass of range column c that shares no card with h.
pub fn compat(h: &Hands, r: &[f32], out: &mut [f32], k: usize) {
    assert!(k % W == 0 && r.len() >= h.n * k && out.len() >= h.n * k);
    for c in (0..k).step_by(W) {
        let mut tot = [0f32; W];
        let mut cs = [[0f32; W]; 64];
        for (i, &(x, y)) in h.c.iter().enumerate() {
            let q = row(r, i, k, c);
            add(&mut tot, q);
            add(&mut cs[x as usize & 63], q);
            add(&mut cs[y as usize & 63], q);
        }
        for (i, &(x, y)) in h.c.iter().enumerate() {
            let q = row(r, i, k, c);
            let (cx, cy) = (&cs[x as usize & 63], &cs[y as usize & 63]);
            let o = row_mut(out, i, k, c);
            for j in 0..W { o[j] = tot[j] - cx[j] - cy[j] + q[j]; }
        }
    }
}

/// M[h][o] = P(h wins) - P(h loses) all-in, averaged over every runout; 0 if the hands share a card.
pub fn equity_matrix(h: &Hands) -> Vec<f32> {
    let n = h.n;
    let nb = h.board.len();
    assert!((3..=5).contains(&nb));
    let deck: Vec<u8> = (0..52).filter(|c| !h.board.contains(c)).collect();
    let mut runs: Vec<Vec<u8>> = vec![];
    match nb {
        5 => runs.push(vec![]),
        4 => for &a in &deck { runs.push(vec![a]) },
        _ => for i in 0..deck.len() { for j in 0..i { runs.push(vec![deck[i], deck[j]]) } },
    }
    let base = mask(&h.board);
    let mut acc = vec![0i16; n * n];
    let mut st = vec![0i32; n];
    let mut ok = vec![0i32; n];
    let mut rs: Vec<i16> = vec![0; n];
    let mut key: Vec<u64> = Vec::with_capacity(n);
    for ro in &runs {
        let rm = mask(ro);
        key.clear();
        for i in 0..n {
            let m = bit(h.c[i].0) | bit(h.c[i].1);
            if m & rm != 0 { ok[i] = 0; } else { ok[i] = 1; st[i] = eval(base | rm | m) as i32; key.push(((st[i] as u64) << 16) | i as u64); }
        }
        key.sort_unstable();
        // dense ranks, so the inner loop runs on 16-bit lanes
        let mut d = 1i16;
        for j in 0..key.len() {
            if j > 0 && key[j] >> 16 != key[j - 1] >> 16 { d += 1; }
            rs[(key[j] & 0xffff) as usize] = d;
        }
        for i in 0..n { if ok[i] == 0 { rs[i] = 0; } }
        for i in 1..n {
            let a = rs[i];
            if a == 0 { continue; }
            let rowi = &mut acc[i * n..i * n + i];
            for (x, &b) in rowi.iter_mut().zip(&rs[..i]) {
                let s = (a > b) as i16 - (a < b) as i16;
                *x += if b == 0 { 0 } else { s };
            }
        }
    }
    let cnt = match nb { 5 => 1.0, 4 => 44.0, _ => 990.0 };
    let mut m = vec![0f32; n * n];
    for i in 0..n {
        let (a, b) = h.c[i];
        for j in 0..i {
            let (c, d) = h.c[j];
            if a == c || a == d || b == c || b == d { continue; }
            let v = acc[i * n + j] as f32 / cnt;
            m[i * n + j] = v;
            m[j * n + i] = -v;
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn showdown_and_compat_match_brute_force() {
        let mut g = Rng::new(3);
        for _ in 0..3 {
            let h = Hands::new(&g.deal(5, &[]));
            let s = Showdown::new(&h);
            let k = 16;
            let r: Vec<f32> = (0..h.n * k).map(|_| g.f()).collect();
            let (mut a, mut b) = (vec![0.; h.n * k], vec![0.; h.n * k]);
            showdown(&h, &s, &r, &mut a, k);
            compat(&h, &r, &mut b, k);
            let m = equity_matrix(&h);
            for i in (0..h.n).step_by(37) {
                let (mut x, mut y, mut z) = (0f32, 0f32, 0f32);
                for j in 0..h.n {
                    let (p, q) = (h.c[i], h.c[j]);
                    if p.0 == q.0 || p.0 == q.1 || p.1 == q.0 || p.1 == q.1 { continue; }
                    let v = r[j * k + 5];
                    y += v;
                    z += v * m[i * h.n + j];
                    x += v * ((s.strength[i] > s.strength[j]) as i32 - (s.strength[i] < s.strength[j]) as i32) as f32;
                }
                assert!((x - a[i * k + 5]).abs() < 0.02 && (y - b[i * k + 5]).abs() < 0.02 && (z - x).abs() < 0.02, "{x} {} {y} {} {z}", a[i * k + 5], b[i * k + 5]);
            }
        }
    }
    #[test]
    fn flop_equity_known() {
        // AhAd vs KhKd on 2c7s9h (no straights/flushes likely): KK has two outs twice
        let p = |s: &str| parse_card(s).unwrap();
        let h = Hands::new(&[p("2c"), p("7s"), p("9c")]);
        let m = equity_matrix(&h);
        let f = |a: &str, b: &str| h.c.iter().position(|&(x, y)| combo_index(x, y) == combo_index(p(a), p(b))).unwrap();
        let v = m[f("Ah", "Ad") * h.n + f("Kh", "Kd")];
        // brute force
        let (mut w, mut t) = (0, 0);
        let dead = [p("2c"), p("7s"), p("9c"), p("Ah"), p("Ad"), p("Kh"), p("Kd")];
        for a in 0..52u8 { for b in 0..a {
            if dead.contains(&a) || dead.contains(&b) { continue; }
            let bd = mask(&[dead[0], dead[1], dead[2], a, b]);
            let (x, y) = (eval(bd | mask(&dead[3..5])), eval(bd | mask(&dead[5..7])));
            w += (x > y) as i32 - (x < y) as i32; t += 1;
        }}
        assert_eq!(t, 990);
        assert!((v - w as f32 / 990.0).abs() < 1e-5);
    }
}
