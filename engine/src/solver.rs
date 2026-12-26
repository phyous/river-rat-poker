//! Discounted CFR+ over one street, both ranges solved at once.
use crate::blas::gemm;
use crate::cards::Hands;
use crate::net::NetCtx;
use crate::terminal::*;
use crate::tree::*;

/// What the solver needs to know about the board.
pub struct Board<'a> {
    pub h: &'a Hands,
    /// river only
    pub sd: Option<&'a Showdown>,
    /// all-in equity matrix, n x n (preflop, flop, turn)
    pub eq: Option<&'a [f32]>,
    /// preflop on 169 classes: compatible-combo share between classes, replaces card removal
    pub mass: Option<&'a [f32]>,
    /// value net bound to this board, for street-end leaves
    pub net: Option<&'a NetCtx<'a>>,
}

/// Safe re-solving (CFR-D gadget). Before the street starts, the opponent may refuse, hand by hand, and take
/// `alt` instead: what that hand was already worth. So no assumption about their range can be exploited.
pub struct Gadget { pub opp: usize, /// counterfactual value of refusing, per hand (pots)
    pub alt: Vec<f32>, /// starting weight per hand
    pub base: Vec<f32>, enter: Vec<f32>, refuse: Vec<f32>, avg: Vec<f32> }
impl Gadget {
    pub fn new(opp: usize, alt: Vec<f32>, base: Vec<f32>) -> Self { let n = alt.len(); Gadget { opp, alt, base, enter: vec![0.0; n], refuse: vec![0.0; n], avg: vec![0.0; n] } }
    fn prob(&self, h: usize) -> f32 { let z = self.enter[h] + self.refuse[h]; if z > 1e-12 { self.enter[h] / z } else { 0.5 } }
}

pub struct Solver<'a> {
    pub gadget: Option<Gadget>,
    /// total iterations planned when `run` is called a few at a time (0: each call knows its own total)
    pub horizon: usize,
    /// iteration count this solve started from (see `start_at`)
    began: usize,
    cache: std::cell::RefCell<crate::net::Cache>,
    /// player whose reaches changed since the last leaf evaluation (0 = both, else p + 1)
    moved: usize,
    pub no_cache: bool,
    /// how often to consult the value net: 0 = twice per iteration, e = once every e iterations
    pub every: usize,
    ask: bool,
    pub t: &'a Tree,
    pub b: Board<'a>,
    n: usize,
    scale: f32,
    /// chips behind at the start of the street
    pub stack: i32,
    pub regret: Vec<f32>,
    pub strat: Vec<f32>,
    pub avg: Vec<f32>,
    /// reach buffers; ridx[node][player] picks one
    reach: Vec<f32>,
    ridx: Vec<[u32; 2]>,
    pub cfv: [Vec<f32>; 2],
    /// fold, show, leaf; [ty][both=0, player0=1, player1=2]
    cols: [[Vec<Col>; 3]; 3],
    pred: Vec<f32>,
    r_in: Vec<f32>,
    r_out: Vec<f32>,
    /// warm-start weight of the average strategy
    pub iters_done: usize,
    /// (node, per-action strategy) that must not change: actions already played
    pub frozen: Vec<(usize, Vec<f32>)>,
    /// predicted strategies for some nodes, blended in with this weight (data-biased response)
    pub model: Vec<(usize, Vec<f32>)>,
    pub trust: f32,
    free: Vec<f32>,
}

#[derive(Clone, Copy)]
struct Col { node: u32, p: u8, w: f32 }

#[derive(Clone, Copy)]
pub struct Opts { pub iters: usize, pub alpha: f32, pub skip: usize, pub alt: bool, pub pred: bool, pub gamma: f32, pub rise: f32 }
impl Opts {
    /// For training labels: the regret memory lengthens during the run and late iterations dominate. About 1.4x less error than `n`
    /// for the same work (riverconv). The number of iterations must be known in advance.
    pub fn label(iters: usize) -> Self { Opts { alpha: 1.0, rise: 2.0, gamma: 30.0, skip: 0, ..Self::n(iters) } }
    pub fn n(iters: usize) -> Self { Opts { iters, alpha: 1.5, skip: iters / 4, alt: true, pred: false, gamma: 4.0, rise: 0.0 } } }

impl<'a> Solver<'a> {
    pub fn new(t: &'a Tree, b: Board<'a>, stack: i32, r0: &[f32], r1: &[f32]) -> Self {
        let n = b.h.n;
        assert!(r0.len() == n && r1.len() == n);
        let mut ridx = vec![[0u32, 1u32]; t.nodes.len()];
        let mut nb = 2u32;
        for (i, nd) in t.nodes.iter().enumerate() {
            if let Kind::Act { player, first, n, .. } = nd.kind {
                for c in first as usize..(first as usize + n as usize) {
                    ridx[c] = ridx[i];
                    ridx[c][player as usize] = nb;
                    nb += 1;
                }
            }
        }
        let mut reach = vec![0f32; nb as usize * n];
        reach[..n].copy_from_slice(r0);
        reach[n..2 * n].copy_from_slice(r1);
        let scale = if t.pot > 0.0 { t.pot } else { t.nodes[0].bets[0].max(t.nodes[0].bets[1]) as f32 };
        let mut cols: [Vec<Col>; 3] = Default::default();
        for (i, nd) in t.nodes.iter().enumerate() {
            let node = i as u32;
            match nd.kind {
                Kind::Act { .. } => {}
                Kind::Fold { loser, amt } => for p in 0..2u8 { cols[0].push(Col { node, p, w: if p == loser { -amt } else { amt } / scale }) },
                Kind::Show { amt } => for p in 0..2u8 { cols[1].push(Col { node, p, w: amt / scale }) },
                Kind::Leaf { pot } => for p in 0..2u8 { cols[2].push(Col { node, p, w: pot / scale }) },
            }
        }
        let m = cols.iter().map(|c| c.len().next_multiple_of(16)).max().unwrap();
        let cols = cols.map(|c| { let f = |p: u8| c.iter().filter(|x| x.p == p).cloned().collect::<Vec<_>>(); let (a, b) = (f(0), f(1)); [c, a, b] });
        let sl = t.slots * n;
        Solver {
            n, scale, stack, regret: vec![0.; sl], strat: vec![0.; sl], avg: vec![0.; sl], reach, ridx,
            cfv: [vec![0.; t.nodes.len() * n], vec![0.; t.nodes.len() * n]],
            cols, pred: vec![], r_in: vec![0.; m * n], r_out: vec![0.; m * n], t, b, iters_done: 0, horizon: 0, began: 0, gadget: None, cache: Default::default(), moved: 0, no_cache: false, every: 0, ask: true, frozen: vec![], model: vec![], trust: 0.0, free: vec![],
        }
    }

    /// Regrets were filled in from elsewhere: count from iteration `age`, so they are neither forgotten at once nor treated as final.
    pub fn start_at(&mut self, age: usize) { self.iters_done = age; self.began = age; }

    pub fn set_ranges(&mut self, r0: &[f32], r1: &[f32]) {
        let n = self.n;
        self.reach[..n].copy_from_slice(r0);
        self.reach[n..2 * n].copy_from_slice(r1);
    }

    fn match_regrets(&mut self, slot: usize, na: usize, pred: bool) {
        let n = self.n;
        let reg = if pred { &self.pred[slot * n..(slot + na) * n] } else { &self.regret[slot * n..(slot + na) * n] };
        let st = &mut self.strat[slot * n..(slot + na) * n];
        let mut sum = [0f32; 1326];
        let sum = &mut sum[..n];
        for a in 0..na { for (s, &r) in sum.iter_mut().zip(&reg[a * n..(a + 1) * n]) { *s += r; } }
        // fold the uniform fallback into (scale, offset) so the inner loop is one multiply-add
        let u = 1.0 / na as f32;
        let mut off = [0f32; 1326];
        let off = &mut off[..n];
        for (s, o) in sum.iter_mut().zip(off.iter_mut()) {
            let z = *s > 1e-12;
            *o = if z { 0.0 } else { u };
            *s = if z { 1.0 / *s } else { 0.0 };
        }
        for a in 0..na {
            for (((x, &r), &s), &o) in st[a * n..(a + 1) * n].iter_mut().zip(&reg[a * n..(a + 1) * n]).zip(sum.iter()).zip(off.iter()) { *x = r * s + o; }
        }
    }

    /// strategy = trust x prediction + (1 - trust) x the free, regret-matched strategy
    fn apply_model(&mut self) {
        if self.model.is_empty() { return; }
        if self.free.is_empty() { self.free = vec![0.0; self.strat.len()]; }
        for (node, st) in &self.model {
            if let Kind::Act { slot, n: na, .. } = self.t.nodes[*node].kind {
                let (o, l) = (slot as usize * self.n, na as usize * self.n);
                let (n, na) = (self.n, na as usize);
                let mut sum = [0f32; 1326];
                for a in 0..na { for (s, &r) in sum[..n].iter_mut().zip(&self.regret[o + a * n..o + (a + 1) * n]) { *s += r; } }
                let u = 1.0 / na as f32;
                let mut off = [0f32; 1326];
                for (s, o) in sum[..n].iter_mut().zip(off[..n].iter_mut()) { let z = *s > 1e-12; *o = if z { 0.0 } else { u }; *s = if z { 1.0 / *s } else { 0.0 }; }
                for a in 0..na { for (((x, &r), &s), &q) in self.free[o + a * n..o + (a + 1) * n].iter_mut().zip(&self.regret[o + a * n..o + (a + 1) * n]).zip(&sum[..n]).zip(&off[..n]) { *x = r * s + q; } }
                let p = self.trust;
                for ((x, &m), &f) in self.strat[o..o + l].iter_mut().zip(st).zip(&self.free[o..o + l]) { *x = p * m + (1.0 - p) * f; }
            }
        }
    }

    fn apply_frozen(&mut self) {
        for (node, st) in &self.frozen {
            if let Kind::Act { slot, .. } = self.t.nodes[*node].kind { self.strat[slot as usize * self.n..][..st.len()].copy_from_slice(st); }
        }
    }

    /// Push reaches down the tree using `strat`.
    fn forward(&mut self) {
        let n = self.n;
        for i in 0..self.t.nodes.len() {
            if let Kind::Act { player, first, n: na, slot } = self.t.nodes[i].kind {
                let src = self.ridx[i][player as usize] as usize;
                for a in 0..na as usize {
                    let dst = self.ridx[first as usize + a][player as usize] as usize;
                    let (lo, hi) = self.reach.split_at_mut(dst * n);
                    let st = &self.strat[(slot as usize + a) * n..(slot as usize + a + 1) * n];
                    for ((d, &s), &r) in hi[..n].iter_mut().zip(st).zip(&lo[src * n..(src + 1) * n]) { *d = s * r; }
                }
            }
        }
    }

    fn terminals(&mut self, who: usize) {
        let n = self.n;
        for ty in 0..3 {
            let cols = &self.cols[ty][if ty == 2 { 0 } else { who }];
            if cols.is_empty() { continue; }
            let k = cols.len().next_multiple_of(16);
            // gather opponent reaches, transposed
            for (blk, cc) in cols.chunks(4).enumerate() {
                let get = |j: usize| {
                    let c = cc[j.min(cc.len() - 1)];
                    let b = self.ridx[c.node as usize][1 - c.p as usize] as usize;
                    &self.reach[b * n..(b + 1) * n]
                };
                gather4([get(0), get(1), get(2), get(3)], &mut self.r_in, k, blk * 4);
            }
            let used = cols.len();
            let used4 = used.next_multiple_of(4);
            if used4 < k { for i in 0..n { self.r_in[i * k + used4..(i + 1) * k].fill(0.0); } }
            let (ri, ro) = (&self.r_in[..n * k], &mut self.r_out[..n * k]);
            match ty {
                0 => match self.b.mass { Some(m) => gemm(false, n, k, n, m, ri, ro, false), None => compat(self.b.h, ri, ro, k) },
                1 => match self.b.sd {
                    Some(sd) => showdown(self.b.h, sd, ri, ro, k),
                    None => gemm(false, n, k, n, self.b.eq.expect("equity matrix"), ri, ro, false),
                },
                _ if !self.ask && self.cache.borrow().reuse(self.b.h, self.b.mass, ri, ro, k) => {}
                _ => {
                    // leaf columns come in pairs (p=0, p=1), input column = opponent's range
                    let pots: Vec<f32> = cols.iter().step_by(2).map(|c| c.w * self.scale).collect();
                    let stacks: Vec<f32> = cols.iter().step_by(2).map(|c| (self.stack - self.t.nodes[c.node as usize].bets[0]) as f32).collect();
                    self.b.net.expect("value net").eval(self.b.h, self.b.eq.unwrap(), ri, ro, k, &pots, &stacks, self.moved, &mut self.cache.borrow_mut());
                }
            }
            for (blk, cc) in cols.chunks(4).enumerate() {
                let mut buf = [[0f32; 1328]; 4];
                scatter4(ro, k, blk * 4, n, &mut buf);
                for (c, b) in cc.iter().zip(&buf) {
                    let d = &mut self.cfv[c.p as usize][c.node as usize * n..(c.node as usize + 1) * n];
                    for (x, &y) in d.iter_mut().zip(b.iter()) { *x = c.w * y; }
                }
            }
        }
    }

    fn backward(&mut self, t: Option<(f32, f32)>, who: usize, pred: bool) {
        let n = self.n;
        for i in (0..self.t.nodes.len()).rev() {
            if let Kind::Act { player, first, n: na, slot } = self.t.nodes[i].kind {
                let (p, f, na, slot) = (player as usize, first as usize, na as usize, slot as usize);
                if who == 0 || who == 2 - p {
                    let (lo, hi) = self.cfv[1 - p].split_at_mut(f * n);
                    let d = &mut lo[i * n..(i + 1) * n];
                    d.copy_from_slice(&hi[..n]);
                    for a in 1..na { for (x, &y) in d.iter_mut().zip(&hi[a * n..(a + 1) * n]) { *x += y; } }
                }
                if who != 0 && who != p + 1 { continue; }
                let (lo, hi) = self.cfv[p].split_at_mut(f * n);
                let d = &mut lo[i * n..(i + 1) * n];
                d.fill(0.0);
                for a in 0..na {
                    let st = &self.strat[(slot + a) * n..(slot + a + 1) * n];
                    for ((x, &y), &s) in d.iter_mut().zip(&hi[a * n..(a + 1) * n]).zip(st) { *x += y * s; }
                }
                let free_v: Option<Vec<f32>> = if t.is_some() && !self.free.is_empty() && self.model.iter().any(|m| m.0 == i) {
                    let mut q = vec![0f32; n];
                    for a in 0..na { for ((x, &y), &s) in q.iter_mut().zip(&hi[a * n..(a + 1) * n]).zip(&self.free[(slot + a) * n..(slot + a + 1) * n]) { *x += y * s; } }
                    Some(q)
                } else { None };
                let base: &[f32] = free_v.as_deref().unwrap_or(d);
                if let Some((disc, w)) = t {
                    let ri = self.ridx[i][p] as usize;
                    let own = &self.reach[ri * n..(ri + 1) * n];
                    for a in 0..na {
                        let rg = &mut self.regret[(slot + a) * n..(slot + a + 1) * n];
                        for ((r, &y), &v) in rg.iter_mut().zip(&hi[a * n..(a + 1) * n]).zip(base.iter()) {
                            *r = (*r * disc + y - v).max(0.0);
                        }
                        if pred {
                            let pr = &mut self.pred[(slot + a) * n..(slot + a + 1) * n];
                            for ((q, (&r, &y)), &v) in pr.iter_mut().zip(rg.iter().zip(&hi[a * n..(a + 1) * n])).zip(d.iter()) { *q = (r + y - v).max(0.0); }
                        }
                        if w > 0.0 {
                            let st = &self.strat[(slot + a) * n..(slot + a + 1) * n];
                            let av = &mut self.avg[(slot + a) * n..(slot + a + 1) * n];
                            for ((x, &s), &o) in av.iter_mut().zip(st).zip(own) { *x += w * s * o; }
                        }
                    }
                }
            }
        }
    }

    pub fn run(&mut self, o: Opts) {
        let all = if self.horizon > 0 { self.horizon } else { o.iters } as f32;
        for _ in 0..o.iters {
            self.iters_done += 1;
            let t = self.iters_done as f32;
            // `rise`: the regret memory lengthens as the solve settles
            let ta = t.powf(o.alpha + o.rise * (t / all).min(1.0));
            let disc = ta / (ta + 1.0);
            let w = ((t - o.skip as f32).max(0.0) / if o.gamma > 6.0 { all } else { 1.0 }).powf(o.gamma);
            if o.pred && self.pred.is_empty() { self.pred = vec![0.0; self.regret.len()]; }
            for who in if o.alt { 1..3 } else { 0..1 } {
                for i in 0..self.t.nodes.len() {
                    if let Kind::Act { player, n: na, slot, .. } = self.t.nodes[i].kind {
                        // with alternating updates only the player who just moved has new regrets
                        if self.iters_done > self.began + 1 && who != 0 && player as usize + 1 == who { continue; }
                        self.match_regrets(slot as usize, na as usize, o.pred);
                    }
                }
                if let Some(g) = &self.gadget {
                    let r = &mut self.reach[g.opp * self.n..(g.opp + 1) * self.n];
                    for (h, x) in r.iter_mut().enumerate() { *x = g.base[h] * g.prob(h); }
                }
                self.apply_model();
                self.apply_frozen();
                self.forward();
                // since the previous half-step only the other player re-matched regrets
                self.moved = if who == 0 || self.iters_done == self.began + 1 || self.no_cache || self.every > 0 { 0 } else { 3 - who };
                // early iterations move a lot, so always ask then
                self.ask = self.every == 0 || (who != 2 && (self.iters_done <= 10 || self.iters_done % self.every == 0));
                self.terminals(who);
                self.backward(Some((disc, w)), who, o.pred);
                if let Some(g) = self.gadget.as_mut().filter(|g| who == 0 || who == g.opp + 1) {
                    let v = &self.cfv[g.opp][..self.n];
                    for h in 0..self.n {
                        let p = g.prob(h);
                        let m = p * v[h] + (1.0 - p) * g.alt[h];
                        g.avg[h] += w * p;
                        g.enter[h] = (g.enter[h] * disc + v[h] - m).max(0.0);
                        g.refuse[h] = (g.refuse[h] * disc + g.alt[h] - m).max(0.0);
                    }
                }
            }
        }
    }

    /// Put the normalised average strategy into `strat`.
    pub fn load_average(&mut self) {
        let n = self.n;
        for i in 0..self.t.nodes.len() {
            if let Kind::Act { n: na, slot, .. } = self.t.nodes[i].kind {
                let (slot, na) = (slot as usize, na as usize);
                for h in 0..n {
                    let s: f32 = (0..na).map(|a| self.avg[(slot + a) * n + h]).sum();
                    if s > 1e-20 { for a in 0..na { self.strat[(slot + a) * n + h] = self.avg[(slot + a) * n + h] / s; } }
                    else {
                        // never reached with its own range: fall back to the current regret strategy
                        let q: f32 = (0..na).map(|a| self.regret[(slot + a) * n + h]).sum();
                        for a in 0..na { self.strat[(slot + a) * n + h] = if q > 1e-12 { self.regret[(slot + a) * n + h] / q } else { 1.0 / na as f32 }; }
                    }
                }
            }
        }
    }

    /// Evaluate the average strategy: afterwards cfv[p][node] holds counterfactual values (pots).
    pub fn eval_average(&mut self) {
        self.load_average();
        if let Some(g) = &self.gadget {
            let z = g.avg.iter().cloned().fold(1e-20, f32::max);
            let r = &mut self.reach[g.opp * self.n..(g.opp + 1) * self.n];
            for (h, x) in r.iter_mut().enumerate() { *x = g.base[h] * g.avg[h] / z; }
        }
        self.apply_frozen();
        self.forward();
        self.moved = 0;
        self.ask = true;
        self.terminals(0);
        self.backward(None, 0, false);
    }

    /// Recompute inner values from (possibly replaced) terminal values, keeping the strategy.
    pub fn propagate(&mut self) { self.backward(None, 0, false); }
    pub fn cfv_at(&self, p: usize, node: usize) -> &[f32] { &self.cfv[p][node * self.n..(node + 1) * self.n] }
    pub fn reach_at(&self, p: usize, node: usize) -> &[f32] {
        let b = self.ridx[node][p] as usize;
        &self.reach[b * self.n..(b + 1) * self.n]
    }
    pub fn strat_at(&self, node: usize, a: usize) -> &[f32] {
        if let Kind::Act { slot, .. } = self.t.nodes[node].kind { let s = slot as usize + a; &self.strat[s * self.n..(s + 1) * self.n] } else { panic!() }
    }
    /// strategy at a node, all actions, [action][hand]
    pub fn strat_node(&self, node: usize) -> &[f32] {
        if let Kind::Act { slot, n: na, .. } = self.t.nodes[node].kind { &self.strat[slot as usize * self.n..(slot as usize + na as usize) * self.n] } else { panic!() }
    }

    /// Total gain from best-responding for both players, as a fraction of the pot, per game.
    /// Call after eval_average (terminal values must be current).
    pub fn exploitability(&self) -> f32 {
        let n = self.n;
        let mut tot = 0.0;
        for p in 0..2 {
            let mut v = self.cfv[p].clone();
            for i in (0..self.t.nodes.len()).rev() {
                if let Kind::Act { player, first, n: na, .. } = self.t.nodes[i].kind {
                    let (lo, hi) = v.split_at_mut(first as usize * n);
                    let d = &mut lo[i * n..(i + 1) * n];
                    d.copy_from_slice(&hi[..n]);
                    for a in 1..na as usize {
                        for (x, &y) in d.iter_mut().zip(&hi[a * n..(a + 1) * n]) { *x = if player as usize == p { x.max(y) } else { *x + y }; }
                    }
                }
            }
            let r = self.reach_at(p, 0);
            tot += v[..n].iter().zip(&self.cfv[p][..n]).zip(r).map(|((b, c), r)| (b - c) * r).sum::<f32>();
        }
        // normalise by the probability that the two ranges are compatible
        let mut o = vec![0f32; n * 16];
        let mut i = vec![0f32; n * 16];
        for h in 0..n { i[h * 16] = self.reach_at(1, 0)[h]; }
        compat(self.b.h, &i, &mut o, 16);
        let z: f32 = (0..n).map(|h| o[h * 16] * self.reach_at(0, 0)[h]).sum();
        tot / z
    }
}

/// 4x4 transpose in a form LLVM turns into shuffles on both NEON and wasm SIMD.
#[inline(always)]
fn t4(m: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let a = [m[0][0], m[1][0], m[0][1], m[1][1]];
    let b = [m[0][2], m[1][2], m[0][3], m[1][3]];
    let c = [m[2][0], m[3][0], m[2][1], m[3][1]];
    let d = [m[2][2], m[3][2], m[2][3], m[3][3]];
    [[a[0], a[1], c[0], c[1]], [a[2], a[3], c[2], c[3]], [b[0], b[1], d[0], d[1]], [b[2], b[3], d[2], d[3]]]
}

/// dst[i][col..col+4] = src[0..4][i]
fn gather4(src: [&[f32]; 4], dst: &mut [f32], k: usize, col: usize) {
    let n = src[0].len();
    let q = n / 4 * 4;
    for i in (0..q).step_by(4) {
        let m = t4([0, 1, 2, 3].map(|j| src[j][i..i + 4].try_into().unwrap()));
        for (r, v) in m.iter().enumerate() { dst[(i + r) * k + col..(i + r) * k + col + 4].copy_from_slice(v); }
    }
    for i in q..n { for j in 0..4 { dst[i * k + col + j] = src[j][i]; } }
}

/// dst[j][i] = src[i][col + j]
fn scatter4(src: &[f32], k: usize, col: usize, n: usize, dst: &mut [[f32; 1328]; 4]) {
    let q = n.next_multiple_of(4).min(1328);
    for i in (0..q).step_by(4) {
        let m = t4([0, 1, 2, 3].map(|r| if i + r < n { src[(i + r) * k + col..(i + r) * k + col + 4].try_into().unwrap() } else { [0.0; 4] }));
        for (j, v) in m.iter().enumerate() { dst[j][i..i + 4].copy_from_slice(v); }
    }
}
