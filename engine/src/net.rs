//! Value-net inference. Mirrors train/net.py; checked against it by train/parity.py.
use crate::blas::gemm;
use crate::cards::*;
use crate::feat::{self, F};
use crate::terminal::compat;
use std::collections::HashMap;

const SPR: [f32; 9] = [0.05, 0.15, 0.4, 1.0, 2.5, 6.0, 15.0, 40.0, 100.0];
const POLY: usize = 6;

pub struct Linear { i: usize, o: usize, wt: Vec<f32>, b: Vec<f32> } // wt is in x out
impl Linear {
    pub fn run(&self, x: &[f32], rows: usize, y: &mut Vec<f32>) {
        y.resize(rows * self.o, 0.0);
        gemm(false, rows, self.o, self.i, x, &self.wt, y, false);
        for r in y.chunks_exact_mut(self.o) { for (v, &b) in r.iter_mut().zip(&self.b) { *v += b; } }
    }
}

pub struct Net {
    d: usize, hist: usize, eqpool: bool, res2: bool,
    e1: Linear, e2: Linear, pin: Linear, /// separate output embeddings; None when the net shares one embedding for reading and writing
    p12: Option<(Linear, Linear)>, c0: Linear, bl: Vec<Linear>, b2: Vec<Linear>, out: Linear,
    mini: Option<Mini>,
}

/// A street in miniature (net.py `mini`): each range splits into `j` learned lines, every hand meets exact equity and blockers
/// against each line and takes the best of `opts` replies.
struct Mini { j: usize, opts: usize, rounds: Vec<(Linear, Linear, f32)> }
const KN: usize = 16;

/// exp good to about 1e-6, simple enough for the compiler to vectorise.
#[inline(always)]
fn fexp(x: f32) -> f32 {
    let x = x.clamp(-80.0, 80.0);
    let i = (x * std::f32::consts::LOG2_E + 0.5).floor();
    let f = x - i * 0.693_359_4 + i * 2.121_944_4e-4;
    let p = 1.0 + f * (1.0 + f * (0.5 + f * (0.166_666_67 + f * (0.041_666_67 + f * (0.008_333_33 + f * 0.001_388_89)))));
    f32::from_bits((((i as i32) + 127) << 23) as u32) * p
}
#[inline(always)]
fn fln(x: f32) -> f32 {      // for x in [1, 8]
    let (m, e) = if x > 5.656_854 { (x * 0.125, 2.079_441_5) } else if x > 2.828_427 { (x * 0.25, 1.386_294_4) } else if x > std::f32::consts::SQRT_2 { (x * 0.5, 0.693_147_2) } else { (x, 0.0) };
    let t = (m - 1.0) / (m + 1.0);
    let q = t * t;
    e + 2.0 * t * (1.0 + q * (0.333_333_34 + q * (0.2 + q * (0.142_857_15 + q * 0.111_111_11))))
}
#[inline(always)]
fn knot(e: f32) -> (usize, f32) { let y = ((e + 1.0) * 0.5 * (KN - 1) as f32).clamp(0.0, KN as f32 - 1.001); let b = y as usize; (b, y - b as f32) }

fn num(h: &str, key: &str) -> usize {
    let k = format!("\"{key}\": ");
    match h.find(&k) { Some(p) => h[p + k.len()..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap(), None => 0 }
}

/// Reads a .rrn file: float32 (RRN1), float16 (RRN2) or per-row 8-bit (RRN3).
pub fn load_tensors(b: &[u8]) -> (String, HashMap<String, (Vec<usize>, Vec<f32>)>) {
    let (half, q8) = (&b[..4] == b"RRN2", &b[..4] == b"RRN3");
    assert!(half || q8 || &b[..4] == b"RRN1", "not a net file");
    let hl = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    let h = std::str::from_utf8(&b[8..8 + hl]).unwrap().to_string();
    let mut p = 8 + hl;
    let mut m = HashMap::new();
    let ts = &h[h.find("\"tensors\": [").unwrap() + 12..];
    // entries look like ["name", [3, 4]]
    for e in ts.split("[\"").skip(1) {
        let name = e[..e.find('"').unwrap()].to_string();
        let s = &e[e.find('[').unwrap() + 1..e.find(']').unwrap()];
        let shape: Vec<usize> = s.split(',').map(|x| x.trim().parse().unwrap()).collect();
        let n: usize = shape.iter().product();
        if q8 {
            // each row: f32 scale, then i8 weights
            let w = *shape.last().unwrap();
            let mut v = Vec::with_capacity(n);
            for _ in 0..n / w {
                let sc = f32::from_le_bytes(b[p..p + 4].try_into().unwrap());
                v.extend(b[p + 4..p + 4 + w].iter().map(|&x| x as i8 as f32 * sc));
                p += 4 + w;
            }
            m.insert(name, (shape, v));
            continue;
        }
        let v: Vec<f32> = if half { b[p..p + 2 * n].chunks_exact(2).map(|c| from_f16(u16::from_le_bytes([c[0], c[1]]))).collect() }
            else { b[p..p + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
        p += n * if half { 2 } else { 4 };
        m.insert(name, (shape, v));
    }
    (h, m)
}

pub fn from_f16(x: u16) -> f32 {
    let (s, e, m) = ((x as u32 & 0x8000) << 16, (x as u32 >> 10) & 31, x as u32 & 0x3ff);
    if e == 0 { let v = m as f32 / 16777216.0; return if s != 0 { -v } else { v }; }
    f32::from_bits(s | ((e + 112) << 23) | (m << 13))
}

pub fn take_linear(m: &mut HashMap<String, (Vec<usize>, Vec<f32>)>, n: &str) -> Linear { linear(m, n) }

fn linear(m: &mut HashMap<String, (Vec<usize>, Vec<f32>)>, n: &str) -> Linear {
    let (s, w) = m.remove(&format!("{n}.w")).unwrap_or_else(|| panic!("missing {n}"));
    let (o, i) = (s[0], s[1]);
    let mut wt = vec![0f32; i * o];
    for r in 0..o { for c in 0..i { wt[c * o + r] = w[r * i + c]; } }
    Linear { i, o, wt, b: m.remove(&format!("{n}.b")).unwrap().1 }
}

pub fn spr_feats(s: f32, out: &mut Vec<f32>) {
    let l = s.max(0.01).ln();
    for c in SPR { out.push((1.0 - (l - c.ln()).abs() / 0.95).max(0.0)); }
    out.push(l / 5.0);
}

impl Net {
    pub fn load(b: &[u8]) -> Net {
        let (h, mut m) = load_tensors(b);
        let nb = num(&h, "blocks");
        let res2 = num(&h, "res2") > 0;
        Net {
            d: num(&h, "d"), hist: num(&h, "hist"), eqpool: num(&h, "eqpool") > 0, res2,
            e1: linear(&mut m, "e1"), e2: linear(&mut m, "e2"), pin: linear(&mut m, "pin"), p12: if num(&h, "tie") > 0 { None } else { Some((linear(&mut m, "p1"), linear(&mut m, "p2"))) }, c0: linear(&mut m, "c0"),
            bl: (0..nb).map(|i| linear(&mut m, &format!("bl.{i}"))).collect(),
            b2: if res2 { (0..nb).map(|i| linear(&mut m, &format!("b2.{i}"))).collect() } else { vec![] },
            out: linear(&mut m, "out"),
            mini: if num(&h, "act") > 0 {
                let beta = m.remove("beta").unwrap().1;
                Some(Mini { j: num(&h, "act"), opts: num(&h, "opts"), rounds: beta.iter().enumerate().map(|(i, b)| (linear(&mut m, &format!("g1.{i}")), linear(&mut m, &format!("g2.{i}")), (1.0 + b.exp()).ln() * 5.0)).collect() })
            } else { None },
        }
    }

    /// Run the hand encoder once for a board.
    pub fn bind<'a>(&'a self, h: &Hands) -> Bound<'a> {
        let n = h.n;
        let mut x = vec![0f32; n * F];
        feat::features(h, &mut x);
        let bf = x[52..104].to_vec();
        let (mut a, mut b) = (vec![], vec![]);
        self.e1.run(&x, n, &mut a);
        for v in &mut a { *v = v.max(0.0); }
        self.e2.run(&a, n, &mut b);
        for (v, w) in a.iter_mut().zip(&b) { *v += w.max(0.0); }
        let (mut p0, mut p1, mut p2) = (vec![], vec![], vec![]);
        self.pin.run(&a, n, &mut p0);
        match &self.p12 { Some((q1, q2)) => { q1.run(&a, n, &mut p1); q2.run(&a, n, &mut p2); } None => { p1 = p0.clone(); p2 = p0.clone(); } }
        Bound { net: self, bf, p0, p1, p2 }
    }
}

pub struct Bound<'a> { net: &'a Net, bf: Vec<f32>, p0: Vec<f32>, p1: Vec<f32>, p2: Vec<f32> }

/// Per-solve memory: equities and embeddings of ranges that have not changed since the last call.
#[derive(Default)]
pub struct Cache { k: usize, ev: Vec<f32>, rn: Vec<f32>, m: Vec<f32>, eq: Vec<f32>, e0: Vec<f32>, sum: Vec<f32> }

impl Cache {
    /// Remember preflop leaf values per unit of opponent mass.
    fn keep_preflop(&mut self, p: &PreNet, r: &[f32], out: &[f32], k: usize) {
        let mut m = vec![0f32; 169 * k];
        gemm(false, 169, k, 169, &p.mass, r, &mut m, false);
        self.k = k;
        self.ev = out[..169 * k].iter().zip(&m).map(|(o, m)| if *m > 1e-9 { o / m } else { 0.0 }).collect();
    }
    /// Remember leaf values per unit of opponent mass.
    fn keep(&mut self, h: &Hands, r: &[f32], out: &[f32], k: usize) {
        let mut m = vec![0f32; h.n * k];
        compat(h, r, &mut m, k);
        self.k = k;
        self.ev = out[..h.n * k].iter().zip(&m).map(|(o, m)| if *m > 1e-12 { o / m } else { 0.0 }).collect();
    }
    /// Leaf values from the last net call, re-weighted by the opponent's current reach.
    pub fn reuse(&self, h: &Hands, mass: Option<&[f32]>, r: &[f32], out: &mut [f32], k: usize) -> bool {
        if self.k != k || self.ev.len() != h.n * k { return false; }
        match mass { Some(m) => gemm(false, h.n, k, h.n, m, r, out, false), None => compat(h, r, out, k) }
        for (o, e) in out[..h.n * k].iter_mut().zip(&self.ev) { *o *= e; }
        true
    }
}

/// Pull every second column (offset `o`) of an [n][k] matrix into [n][k2], and back.
fn half(src: &[f32], n: usize, k: usize, o: usize, k2: usize, dst: &mut Vec<f32>) {
    dst.clear();
    dst.resize(n * k2, 0.0);
    for (d, s) in dst.chunks_exact_mut(k2).zip(src.chunks_exact(k)) { for j in 0..k / 2 { d[j] = s[2 * j + o]; } }
}
fn unhalf(src: &[f32], k: usize, o: usize, k2: usize, dst: &mut [f32]) {
    for (d, s) in dst.chunks_exact_mut(k).zip(src.chunks_exact(k2)) { for j in 0..k / 2 { d[2 * j + o] = s[j]; } }
}

/// Anything that can value street-end leaves.
pub enum NetCtx<'a> { Board(Bound<'a>), Preflop(&'a PreNet), /// no net: every river solved alongside the turn
    Joint(&'a (dyn StreetEnds + 'a)) }
/// Something other than a net that prices street ends: same columns as `NetCtx::eval`, values in pots times opponent mass.
pub trait StreetEnds: Sync { fn eval(&self, n: usize, r: &[f32], out: &mut [f32], k: usize, nl: usize); }

impl NetCtx<'_> {
    /// `r` is [n][k]: columns 2l, 2l+1 are the ranges facing player 0 and player 1 at leaf l.
    /// Writes counterfactual values in pots (EV times compatible opponent mass).
    /// `moved`: 0 if every range is new, else 1 + the player whose ranges changed since the last call.
    pub fn eval(&self, h: &Hands, eq: &[f32], r: &[f32], out: &mut [f32], k: usize, pots: &[f32], stacks: &[f32], moved: usize, c: &mut Cache) {
        match self { NetCtx::Joint(j) => { j.eval(h.n, r, out, k, pots.len()); c.keep(h, r, out, k); } NetCtx::Board(b) => b.eval(h, eq, r, out, k, pots, stacks, moved, c), NetCtx::Preflop(p) => { p.eval(r, out, k, pots, stacks); c.keep_preflop(p, r, out, k); } }
    }
}

impl Bound<'_> {
    /// Recompute normalised ranges, compatible mass, equity and embedding for one player's columns.
    #[allow(clippy::too_many_arguments)]
    fn refresh(&self, h: &Hands, eqm: &[f32], r: &[f32], k: usize, live: usize, o: usize, ca: &mut Cache) {
        let (n, d) = (h.n, self.net.d);
        let k2 = (k / 2).next_multiple_of(16);
        let mut x = vec![];
        half(r, n, k, o, k2, &mut x);
        let mut sum = vec![0f32; k2];
        for row in x.chunks_exact(k2) { for (s, v) in sum.iter_mut().zip(row) { *s += v; } }
        let inv: Vec<f32> = sum.iter().map(|&s| if s > 1e-12 { 1.0 / s } else { 0.0 }).collect();
        let add: Vec<f32> = (0..k2).map(|c| if 2 * c < live && sum[c] <= 1e-12 { 1.0 / n as f32 } else { 0.0 }).collect();
        for row in x.chunks_exact_mut(k2) { for c in 0..k2 { row[c] = row[c] * inv[c] + add[c]; } }
        let (mut m, mut eq, mut e) = (vec![0f32; n * k2], vec![0f32; n * k2], vec![0f32; d * k2]);
        compat(h, &x, &mut m, k2);
        gemm(false, n, k2, n, eqm, &x, &mut eq, false);
        for (e, q) in eq.iter_mut().zip(m.iter_mut()) { *q = q.max(0.0); *e = if *q > 1e-5 { *e / *q } else { 0.0 }; }
        gemm(true, d, k2, n, &self.p0, &x, &mut e, false);
        unhalf(&x, k, o, k2, &mut ca.rn);
        unhalf(&m, k, o, k2, &mut ca.m);
        unhalf(&eq, k, o, k2, &mut ca.eq);
        unhalf(&e, k, o, k2, &mut ca.e0);
        for j in 0..k / 2 { ca.sum[2 * j + o] = sum[j]; }
    }
    #[allow(clippy::too_many_arguments)]
    fn eval(&self, h: &Hands, eqm: &[f32], r: &[f32], out: &mut [f32], k: usize, pots: &[f32], stacks: &[f32], moved: usize, ca: &mut Cache) {
        let (n, net, nl) = (h.n, self.net, pots.len());
        let d = net.d;
        let live = 2 * nl;
        if moved == 0 || ca.k != k {
            *ca = Cache { k, ev: vec![], rn: vec![0.0; n * k], m: vec![0.0; n * k], eq: vec![0.0; n * k], e0: vec![0.0; d * k], sum: vec![0.0; k] };
            // even columns face player 0, so they are player 1's ranges; odd ones are player 0's
            for o in 0..2 { self.refresh(h, eqm, r, k, live, o, ca); }
        } else {
            self.refresh(h, eqm, r, k, live, 2 - moved, ca);
        }
        let Cache { rn, m, eq, e0, sum, ev, .. } = ca;
        let mut e1 = vec![];
        if net.eqpool {
            let mut t = vec![0f32; n * k];
            for i in 0..n { for l in 0..nl {
                t[i * k + 2 * l] = rn[i * k + 2 * l + 1] * eq[i * k + 2 * l];
                t[i * k + 2 * l + 1] = rn[i * k + 2 * l] * eq[i * k + 2 * l + 1];
            }}
            e1 = vec![0f32; d * k];
            gemm(true, d, k, n, &self.p0, &t, &mut e1, false);
        }
        let kh = net.hist;
        let mut hs = vec![0f32; kh * k];
        if kh > 0 {
            for i in 0..n { for c in 0..live {
                let w = rn[i * k + (c ^ 1)] * 4.0;
                if w == 0.0 { continue; }
                let y = (eq[i * k + c] + 1.0) * 0.5 * (kh - 1) as f32;
                let b = (y.max(0.0) as usize).min(kh - 2);
                let f = y - b as f32;
                hs[b * k + c] += w * (1.0 - f);
                hs[(b + 1) * k + c] += w * f;
            }}
        }
        let ni = net.c0.i;
        let mut x: Vec<f32> = Vec::with_capacity(nl * ni);
        for l in 0..nl {
            for p in 0..2 { for j in 0..d { x.push(e0[j * k + 2 * l + 1 - p]); } }
            if net.eqpool { for p in 0..2 { for j in 0..d { x.push(e1[j * k + 2 * l + p]); } } }
            for p in 0..2 { for j in 0..kh { x.push(hs[j * k + 2 * l + p]); } }
            x.extend(&self.bf);
            spr_feats(stacks[l] / pots[l], &mut x);
        }
        let (mut a, mut b, mut c2) = (vec![], vec![], vec![]);
        net.c0.run(&x, nl, &mut a);
        for v in &mut a { *v = v.max(0.0); }
        for (i, bl) in net.bl.iter().enumerate() {
            bl.run(&a, nl, &mut b);
            for v in &mut b { *v = v.max(0.0); }
            if net.res2 { net.b2[i].run(&b, nl, &mut c2); for (v, w) in a.iter_mut().zip(&c2) { *v += w; } }
            else { for (v, w) in a.iter_mut().zip(&b) { *v += w; } }
        }
        let mut o = vec![];
        net.out.run(&a, nl, &mut o);
        let w = 2 * d + POLY;
        let mut g = vec![0f32; d * k];
        let mut g2 = vec![0f32; d * k];
        for c in 0..live { for j in 0..d { g[j * k + c] = o[c * w + j]; g2[j * k + c] = o[c * w + d + j]; } }
        gemm(false, n, k, d, &self.p1, &g, out, false);
        let mut v2 = vec![0f32; n * k];
        gemm(false, n, k, d, &self.p2, &g2, &mut v2, false);
        if let Some(q) = &net.mini { if q.j <= 4 && q.opts <= 4 { self.mini::<4>(q, h, eqm, &a, rn, m, eq, k, live, out); } else { self.mini::<8>(q, h, eqm, &a, rn, m, eq, k, live, out); } }
        let co: Vec<[f32; POLY]> = (0..k).map(|c| if c < live { o[c * w + 2 * d..(c + 1) * w].try_into().unwrap() } else { [0.0; POLY] }).collect();
        let (mut num, mut den) = (vec![0f32; nl], vec![0f32; nl]);
        for i in 0..n {
            let (o, v2, eq, m, rn) = (&mut out[i * k..(i + 1) * k], &v2[i * k..(i + 1) * k], &eq[i * k..(i + 1) * k], &m[i * k..(i + 1) * k], &rn[i * k..(i + 1) * k]);
            for c in 0..live {
                let (e, q) = (eq[c], &co[c]);
                o[c] += 0.5 * e + e * v2[c] + q[0] + e * (q[1] + e * (q[2] + e * q[3])) + q[4] * (e - 0.25).max(0.0) + q[5] * (-e - 0.25).max(0.0);
                let z = rn[c ^ 1] * m[c];
                num[c / 2] += o[c] * z;
                den[c / 2] += z;
            }
        }
        for i in 0..n { for c in 0..live {
            let s = num[c / 2] / den[c / 2].max(1e-9);
            // back to the caller's scale: EV times the real (unnormalised) compatible mass
            out[i * k + c] -= s;
        } }
        ev.clear();
        ev.extend_from_slice(&out[..n * k]);
        for i in 0..n { for c in 0..live { out[i * k + c] *= m[i * k + c] * sum[c]; } }
    }
}

impl Bound<'_> {
    /// Adds what the miniature street says to `out` [n][k]. `x`: core activations per leaf; column c = 2l+p belongs to player p, whose own range is in column c^1 of `rn`.
    /// Lines and replies are handled L (4 or 8) at a time so the compiler can use vector instructions.
    #[allow(clippy::too_many_arguments)]
    fn mini<const L: usize>(&self, q: &Mini, h: &Hands, eqm: &[f32], x: &[f32], rn: &[f32], m: &[f32], eq: &[f32], k: usize, live: usize, out: &mut [f32]) {
        let (n, d, jn, kn, nl) = (h.n, self.net.d, q.j, q.opts, live / 2);
        assert!(jn <= L && kn <= L);
        let (jo, kj) = (jn - 1, (k * jn).next_multiple_of(16));
        let ky = k * jo;
        let (mut g, mut co) = (vec![], vec![]);
        let mut val: Vec<[f32; L]> = vec![[0.0; L]; if q.rounds.len() > 1 { n * live } else { 0 }];
        for (t, (g1, g2, be)) in q.rounds.iter().enumerate() {
            g1.run(x, nl, &mut g);
            g2.run(x, nl, &mut co);
            let w = d + 2 * KN + if t > 0 { kn } else { 0 };
            let mut gm = vec![0f32; d * kj];
            // knots per column, lines side by side; lines that do not exist never win the softmax
            let mut kt = vec![[0f32; L]; live * 2 * KN];
            let mut kv = vec![[0f32; L]; if t > 0 { live * kn } else { 0 }];
            for c in 0..live { for j in 0..jn {
                let r = &g[(c * jn + j) * w..][..w];
                for i in 0..d { gm[i * kj + c * jn + j] = r[i]; }
                for i in 0..2 * KN { kt[c * 2 * KN + i][j] = 4.0 * r[d + i]; }
                if t > 0 { for o in 0..kn { kv[c * kn + o][j] = 4.0 * r[d + 2 * KN + o]; } }
            } }
            let mut l = vec![0f32; n * kj];
            gemm(false, n, kj, d, &self.p0, &gm, &mut l, false);
            // who takes which line
            let mut y = vec![0f32; n * ky];
            for i in 0..n {
                let (l, y, eq, rn) = (&l[i * kj..(i + 1) * kj], &mut y[i * ky..(i + 1) * ky], &eq[i * k..(i + 1) * k], &rn[i * k..(i + 1) * k]);
                for c in 0..live {
                    let ((b0, f0), (b1, f1)) = (knot(eq[c]), knot(eq[c ^ 1]));
                    let kt: &[[f32; L]; 2 * KN] = kt[c * 2 * KN..(c + 1) * 2 * KN].try_into().unwrap();
                    let (k0, k1, k2, k3) = (&kt[b0 & 15], &kt[(b0 + 1) & 15], &kt[KN + (b1 & 15)], &kt[KN + ((b1 + 1) & 15)]);
                    let mut z = [-1e9f32; L];
                    z[..jn].copy_from_slice(&l[c * jn..(c + 1) * jn]);
                    for j in 0..L { z[j] += k0[j] * (1.0 - f0) + k1[j] * f0 + k2[j] * (1.0 - f1) + k3[j] * f1; }
                    if t > 0 { for (o, v) in kv[c * kn..(c + 1) * kn].iter().zip(&val[i * live + c]) { for j in 0..L { z[j] += o[j] * v; } } }
                    let top = z.iter().cloned().fold(f32::MIN, f32::max);
                    for z in &mut z { *z = fexp(*z - top); }
                    let u = rn[c ^ 1] / z.iter().sum::<f32>();
                    // the other player faces this range
                    for j in 0..jo { y[(c ^ 1) * jo + j] = u * z[j]; }
                }
            }
            let (mut a, mut b) = (vec![0f32; n * ky], vec![0f32; n * ky]);
            gemm(false, n, ky, n, eqm, &y, &mut a, false);
            compat(h, &y, &mut b, ky);
            // reply weights, the last line folded in: it is whatever remains of the whole range
            let nf = 2 * jn + 1;
            let mut cw = vec![[-1e9f32; L]; live * (2 + 2 * jo)];
            for c in 0..live { for o in 0..kn {
                let (r, w) = (&co[(c * kn + o) * nf..][..nf], &mut cw[c * (2 + 2 * jo)..(c + 1) * (2 + 2 * jo)]);
                w[0][o] = r[2 * jn];
                w[1][o] = r[jn - 1];
                for j in 0..jo { w[2 + j][o] = r[j] - r[jn - 1]; w[2 + jo + j][o] = r[jn + j] - r[2 * jn - 1]; }
            } }
            let rest: Vec<[f32; L]> = (0..live).map(|c| { let mut v = [0f32; L]; for o in 0..kn { v[o] = co[(c * kn + o) * nf + 2 * jn - 1]; } v }).collect();
            for v in &mut cw { for o in kn..L { v[o] = 0.0; } }
            for c in 0..live { for o in kn..L { cw[c * (2 + 2 * jo)][o] = -1e9; } }
            let ib = 1.0 / be;
            for i in 0..n {
                let (a, b, m, eq, o_) = (&a[i * ky..(i + 1) * ky], &b[i * ky..(i + 1) * ky], &m[i * k..(i + 1) * k], &eq[i * k..(i + 1) * k], &mut out[i * k..(i + 1) * k]);
                for c in 0..live {
                    let (im, has) = if m[c] > 1e-5 { (1.0 / m[c], 1.0) } else { (0.0, 0.0) };
                    let w = &cw[c * (2 + 2 * jo)..(c + 1) * (2 + 2 * jo)];
                    let mut v = w[0];
                    let (e, r) = (eq[c] * has, &rest[c]);
                    for o in 0..L { v[o] += w[1][o] * e + r[o] * has; }
                    for j in 0..jo {
                        let (x, y, wa, wb) = (a[c * jo + j] * im, b[c * jo + j].max(0.0) * im, &w[2 + j], &w[2 + jo + j]);
                        for o in 0..L { v[o] += wa[o] * x + wb[o] * y; }
                    }
                    if t + 1 < q.rounds.len() { val[i * live + c] = v; }
                    let top = v.iter().cloned().fold(f32::MIN, f32::max);
                    for v in &mut v { *v = fexp((*v - top) * be); }
                    o_[c] += top + fln(v.iter().sum::<f32>()) * ib;
                }
            }
        }
    }
}

/// End-of-preflop net on the 169 starting-hand classes.
pub struct PreNet { ls: Vec<Linear>, /// class vs class: win-lose mass and compatible-combo share
    pub cls: Vec<u8>, pub eq: Vec<f32>, pub mass: Vec<f32> }

/// Class of each combo: pairs on the diagonal, suited above it. Matches train/prenet.py.
pub fn class_of(a: u8, b: u8) -> u8 {
    let (hi, lo) = ((a.max(b) >> 2) as usize, (a.min(b) >> 2) as usize);
    (if a & 3 == b & 3 { hi * 13 + lo } else { lo * 13 + hi }) as u8
}

impl PreNet {
    pub fn load(b: &[u8]) -> PreNet {
        let (h, mut m) = load_tensors(b);
        let nl = num(&h, "layers");
        PreNet {
            ls: (0..nl).map(|i| linear(&mut m, &format!("l{i}"))).collect(),
            cls: combos().iter().map(|&(a, b)| class_of(a, b)).collect(),
            eq: m.remove("eq").unwrap().1, mass: m.remove("mass").unwrap().1,
        }
    }
    /// 1326 x 1326 all-in matrix from class equities (suit interactions inside a class are averaged).
    pub fn equity_1326(&self) -> Vec<f32> {
        let c = combos();
        let mut m = vec![0f32; NCOMBO * NCOMBO];
        for i in 0..NCOMBO { for j in 0..NCOMBO {
            let (a, b) = (c[i], c[j]);
            if a.0 == b.0 || a.0 == b.1 || a.1 == b.0 || a.1 == b.1 { continue; }
            let (x, y) = (self.cls[i] as usize, self.cls[j] as usize);
            m[i * NCOMBO + j] = self.eq[x * 169 + y] / self.mass[x * 169 + y].max(1e-9);
        }}
        m
    }
    /// The preflop "board" in class space: 169 hands, class-to-class equity and compatibility.
    pub fn board<'a>(&'a self, h169: &'a Hands, net: &'a NetCtx<'a>) -> crate::solver::Board<'a> {
        crate::solver::Board { h: h169, sd: None, eq: Some(&self.eq), mass: Some(&self.mass), net: Some(net) }
    }
    pub fn hands169() -> Hands { Hands { board: vec![], n: 169, c: vec![], idx: vec![] } }
    /// Total mass per class of a 1326 range.
    pub fn to_classes(&self, r: &[f32]) -> Vec<f32> { let mut o = vec![0f32; 169]; for (i, &x) in r.iter().enumerate() { o[self.cls[i] as usize] += x; } o }
    /// Spread a per-class quantity back over combos (same value for every combo of the class).
    pub fn spread(&self, v: &[f32]) -> Vec<f32> { self.cls.iter().map(|&c| v[c as usize]).collect() }

    /// `r`: class masses [169][k]; writes per-combo counterfactual values.
    pub fn eval(&self, r: &[f32], out: &mut [f32], k: usize, pots: &[f32], stacks: &[f32]) {
        let nl = pots.len();
        let live = 2 * nl;
        let mut sum = vec![0f32; k];
        for row in r[..169 * k].chunks_exact(k) { for (s, x) in sum.iter_mut().zip(row) { *s += x; } }
        let mut cr = r[..169 * k].to_vec();
        for row in cr.chunks_exact_mut(k) { for j in 0..k { row[j] = if j < live { if sum[j] > 1e-12 { row[j] / sum[j] } else { 1.0 / 169.0 } } else { 0.0 }; } }
        let (mut e, mut m) = (vec![0f32; 169 * k], vec![0f32; 169 * k]);
        gemm(false, 169, k, 169, &self.eq, &cr, &mut e, false);
        gemm(false, 169, k, 169, &self.mass, &cr, &mut m, false);
        let mut x = vec![];
        for l in 0..nl {
            for p in 0..2 { for c in 0..169 { x.push(cr[c * k + 2 * l + 1 - p] * 8.0); } }
            for p in 0..2 { for c in 0..169 { let j = c * k + 2 * l + p; x.push(e[j] / m[j].max(1e-6)); } }
            spr_feats(stacks[l] / pots[l], &mut x);
        }
        let mut y = vec![];
        for (i, l) in self.ls.iter().enumerate() {
            l.run(&x, nl, &mut y);
            if i + 1 < self.ls.len() {
                for v in &mut y { *v = v.max(0.0); }
                if y.len() == x.len() { for (a, b) in y.iter_mut().zip(&x) { *a += b; } }
            }
            std::mem::swap(&mut x, &mut y);
        }
        out[..169 * k].fill(0.0);
        for l in 0..nl {
            let (mut a, mut z) = (0f32, 0f32);
            for p in 0..2 { for c in 0..169 {
                let j = c * k + 2 * l + p;
                out[j] = x[l * 338 + p * 169 + c] + 0.5 * e[j] / m[j].max(1e-6);
                let w = cr[c * k + 2 * l + 1 - p] * m[j];
                a += out[j] * w;
                z += w;
            }}
            for p in 0..2 { for c in 0..169 { let j = c * k + 2 * l + p; out[j] = (out[j] - a / z.max(1e-9)) * m[j] * sum[2 * l + p]; } }
        }
    }
}
