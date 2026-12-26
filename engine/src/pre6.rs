//! Preflop for 3 to 6 players: one 6-seat betting tree in class space (169 hands), solved with CFR.
//! Seats in acting order: 0 UTG, 1 HJ, 2 CO, 3 BTN, 4 SB, 5 BB. An n-player game is the subtree
//! after the first 6-n seats fold. Solved separately for several stack depths. Two players left -> the heads-up value net; more -> an equity model.
use crate::cards::Hands;

pub const N: usize = 6;
/// Stack depths, in big blinds, that ship with the site.
pub const DEPTHS: [f32; 5] = [200.0, 100.0, 50.0, 25.0, 12.0];
pub const MAX_CALLERS: u8 = 2;
/// Position after the flop: lower acts first. SB, BB, UTG, HJ, CO, BTN.
pub const POST: [u8; N] = [2, 3, 4, 5, 0, 1];

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum K { Act, Won, AllIn, Flop }

#[derive(Clone, Debug)]
pub struct Node {
    pub kind: K,
    pub player: u8,
    pub level: u8,
    pub folded: u8, // bit per seat
    pub parent: u32,
    pub first: u32,
    pub n: u8,
    /// what each child is, in order: b'f', b'c' (call or check), b'r'
    pub acts: [u8; 3],
    pub bets: [f32; N], // big blinds
    pub slot: u32,
}

struct St { turn: usize, left: u8, callers: u8 }

pub struct Tree { pub depth: f32, pub nodes: Vec<Node>, pub slots: usize, /// start of each breadth-first layer
    pub layers: Vec<usize> }

/// Raise-to size in big blinds.
pub fn raise_to(level: u8, p: usize, bets: &[f32; N], folded: u8, depth: f32) -> f32 {
    let top = bets.iter().cloned().fold(0.0, f32::max);
    let callers = (0..N).filter(|&q| q != p && folded >> q & 1 == 0 && bets[q] == top).count() as f32;
    let x = match level {
        // smaller opens when stacks are short
        0 => { let limpers = callers - if p == 5 { 0.0 } else { 1.0 }; (if p >= 4 { 3.0f32 } else { 2.5 }).min(if depth < 40.0 { 2.2 } else { 9.0 }) + limpers.max(0.0) }
        1 => top * if p >= 4 { 4.2 } else { 3.2 } + (callers - 1.0).max(0.0) * top,
        2 => top * 2.4 + (callers - 1.0).max(0.0) * top,
        _ => depth,
    };
    // a raise that commits most of the stack is all in; very short stacks only shove
    if x > 0.45 * depth || depth <= 14.0 { depth } else { x }
}

impl Tree {
    pub fn build(depth: f32) -> Tree {
        let mut t = Tree { depth, nodes: vec![], slots: 0, layers: vec![0] };
        let root = Node { kind: K::Act, player: 0, level: 0, folded: 0, parent: 0, first: 0, n: 0, acts: [0; 3], bets: [0.0, 0.0, 0.0, 0.0, 0.5, 1.0], slot: 0 };
        t.nodes.push(root);
        let mut layer = vec![(0usize, St { turn: 0, left: N as u8, callers: 0 })];
        while !layer.is_empty() {
            t.layers.push(t.nodes.len());
            let mut next = vec![];
            for (id, st) in layer {
                let nd = t.nodes[id].clone();
                let mut p = st.turn % N;
                while nd.folded >> p & 1 == 1 { p = (p + 1) % N; }
                let top = nd.bets.iter().cloned().fold(0.0, f32::max);
                let need = top > nd.bets[p];
                let mut kids: Vec<(u8, Node, St)> = vec![];
                let base = Node { parent: id as u32, ..nd.clone() };
                if need { kids.push((b'f', Node { folded: nd.folded | 1 << p, ..base.clone() }, St { turn: p + 1, left: st.left - 1, callers: st.callers })); }
                if !need || nd.level == 0 || st.callers < MAX_CALLERS {
                    let mut b = nd.bets;
                    b[p] = top;
                    kids.push((b'c', Node { bets: b, ..base.clone() }, St { turn: p + 1, left: st.left - 1, callers: st.callers + (need && nd.level > 0) as u8 }));
                }
                if top < depth && nd.level < 4 {
                    let mut b = nd.bets;
                    b[p] = raise_to(nd.level, p, &nd.bets, nd.folded, depth);
                    let level = if b[p] >= depth { 4 } else { nd.level + 1 };
                    kids.push((b'r', Node { bets: b, level, ..base.clone() }, St { turn: p + 1, left: (N as u32 - nd.folded.count_ones()) as u8 - 1, callers: 0 }));
                }
                let first = t.nodes.len() as u32;
                let me = &mut t.nodes[id];
                me.kind = K::Act;
                me.player = p as u8;
                me.first = first;
                me.n = kids.len() as u8;
                me.slot = t.slots as u32;
                for (j, k) in kids.iter().enumerate() { me.acts[j] = k.0; }
                t.slots += kids.len();
                for (_, mut c, s) in kids {
                    let alive = N as u32 - c.folded.count_ones();
                    let done = s.left == 0;
                    c.kind = if alive == 1 { K::Won } else if done && c.bets.iter().cloned().fold(0.0, f32::max) >= depth { K::AllIn } else if done { K::Flop } else { K::Act };
                    let i = t.nodes.len();
                    if c.kind == K::Act { next.push((i, s)); }
                    t.nodes.push(c);
                }
            }
            layer = next;
        }
        t
    }
    pub fn child(&self, id: usize, a: u8) -> Option<usize> {
        let n = &self.nodes[id];
        (0..n.n as usize).find(|&j| n.acts[j] == a).map(|j| n.first as usize + j)
    }
}

/// The shipped strategy: probabilities for every decision the bot can plausibly face.
pub struct Table { pub tree: Tree, off: Vec<u32>, prob: Vec<u8> }

impl Table {
    /// layout: "RRP7", depth f32, node count u32, bitmap of kept nodes, then per kept decision (n-1) x 169 bytes (last action implied)
    pub fn load(b: &[u8]) -> Table {
        assert_eq!(&b[..4], b"RRP7");
        let tree = Tree::build(f32::from_le_bytes(b[4..8].try_into().unwrap()));
        let b = &b[4..];
        assert_eq!(u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize, tree.nodes.len(), "table does not match this tree");
        let bm = tree.nodes.len().div_ceil(8);
        let mut off = vec![u32::MAX; tree.nodes.len()];
        let mut p = 0u32;
        for i in 0..tree.nodes.len() { if b[8 + i / 8] >> (i % 8) & 1 == 1 { off[i] = p; p += (tree.nodes[i].n as u32 - 1) * 169; } }
        Table { tree, off, prob: b[8 + bm..].to_vec() }
    }
    pub fn has(&self, node: usize) -> bool { self.off[node] != u32::MAX }
    /// [action][class], or None if this spot was pruned
    pub fn probs(&self, node: usize) -> Option<Vec<[f32; 169]>> {
        if !self.has(node) { return None; }
        let na = self.tree.nodes[node].n as usize;
        let mut v = vec![[0f32; 169]; na];
        for c in 0..169 {
            let mut s = 0.0;
            for a in 0..na - 1 { let x = self.prob[self.off[node] as usize + a * 169 + c] as f32 / 255.0; v[a][c] = x; s += x; }
            v[na - 1][c] = (1.0 - s).max(0.0);
        }
        Some(v)
    }
}

#[cfg(feature = "native")]
pub mod solve {
    use super::*;
    use crate::{blas::gemm, net::PreNet};
    use rayon::prelude::*;

    pub struct Cfr<'a> {
        pub t: &'a Tree, net: &'a PreNet,
        regret: Vec<f32>, pub strat: Vec<f32>, avg: Vec<f32>,
        /// one reach buffer per (decision, action) plus one start buffer per seat
        ridx: Vec<[u32; N]>,
        reach: Vec<f32>, mass: Vec<f32>, share: Vec<f32>, sum: Vec<f32>,
        owner: Vec<u8>,
        realize: Vec<[Vec<f32>; 2]>,
        size: Vec<f32>,
        flop2: Vec<u32>,
    }

    const C: usize = 169;
    struct Ptr(*mut f32);
    unsafe impl Sync for Ptr {}
    impl Ptr { #[allow(clippy::mut_from_ref)] unsafe fn row(&self, i: usize, n: usize) -> &mut [f32] { std::slice::from_raw_parts_mut(self.0.add(i * n), n) } }

    impl<'a> Cfr<'a> {
        pub fn new(t: &'a Tree, net: &'a PreNet) -> Self {
            let mut ridx = vec![[0u32; N]; t.nodes.len()];
            for (p, x) in ridx[0].iter_mut().enumerate() { *x = p as u32; }
            let mut owner: Vec<u8> = (0..N as u8).collect();
            for i in 0..t.nodes.len() {
                let nd = &t.nodes[i];
                if nd.kind != K::Act { continue; }
                for j in 0..nd.n as usize {
                    ridx[nd.first as usize + j] = ridx[i];
                    ridx[nd.first as usize + j][nd.player as usize] = (N + nd.slot as usize + j) as u32;
                    owner.push(nd.player);
                }
            }
            let nb = N + t.slots;
            let size: Vec<f32> = net.to_classes(&vec![1.0; 1326]);
            let mut reach = vec![0f32; nb * C];
            for p in 0..N { for c in 0..C { reach[p * C + c] = size[c] / 1326.0; } }
            let sl = t.slots * C;
            let mut s = Cfr { t, net, regret: vec![0.0; sl], strat: vec![0.0; sl], avg: vec![0.0; sl], ridx, reach, mass: vec![0.0; nb * C], share: vec![0.0; nb * C], sum: vec![0.0; nb], owner, realize: vec![], size,
                flop2: (0..t.nodes.len()).filter(|&i| t.nodes[i].kind == K::Flop && N as u32 - t.nodes[i].folded.count_ones() == 2).map(|i| i as u32).collect() };
            s.realize = [1.0f32, 3.0, 8.0, 20.0, 50.0].iter().map(|&spr| s.realization(spr)).collect();
            for p in 0..N { s.push(p); }
            s
        }

        /// How much of its raw equity each class keeps, out of / in position, against a typical wide range.
        fn realization(&self, spr: f32) -> [Vec<f32>; 2] {
            let k = 16;
            let mut r = vec![0f32; C * k];
            for c in 0..C { let v = self.size[c] / 1326.0; r[c * k] = v; r[c * k + 1] = v; }
            let mut o = vec![0f32; C * k];
            self.net.eval(&r, &mut o, k, &[1.0], &[spr]);
            let (mut e, mut m) = (vec![0f32; C], vec![0f32; C]);
            let one: Vec<f32> = self.size.iter().map(|x| x / 1326.0).collect();
            gemm(false, C, 1, C, &self.net.eq, &one, &mut e, false);
            gemm(false, C, 1, C, &self.net.mass, &one, &mut m, false);
            [0, 1].map(|p| (0..C).map(|c| ((o[c * k + p] / m[c] + 0.5) / (0.5 + 0.5 * e[c] / m[c])).clamp(0.3, 2.0)).collect())
        }

        /// Re-match player p's regrets and push the new reaches down, then refresh the derived columns.
        fn push(&mut self, p: usize) {
            let t = self.t;
            for i in 0..t.nodes.len() {
                let nd = &t.nodes[i];
                if nd.kind != K::Act || nd.player as usize != p { continue; }
                let (s, na) = (nd.slot as usize, nd.n as usize);
                for c in 0..C {
                    let z: f32 = (0..na).map(|a| self.regret[(s + a) * C + c]).sum();
                    for a in 0..na { self.strat[(s + a) * C + c] = if z > 1e-12 { self.regret[(s + a) * C + c] / z } else { 1.0 / na as f32 }; }
                }
                self.spread(i);
            }
            self.columns(Some(p));
        }
        fn spread(&mut self, i: usize) {
            let nd = &self.t.nodes[i];
            let src = self.ridx[i][nd.player as usize] as usize;
            for a in 0..nd.n as usize {
                let dst = N + nd.slot as usize + a;
                for c in 0..C { self.reach[dst * C + c] = self.reach[src * C + c] * self.strat[(nd.slot as usize + a) * C + c]; }
            }
        }
        /// Compatible mass and conditional equity share for every reach buffer of player p.
        fn columns(&mut self, p: Option<usize>) {
            let ids: Vec<usize> = (0..self.owner.len()).filter(|&b| p.is_none_or(|p| self.owner[b] as usize == p)).collect();
            let (mp, sp, zp) = (Ptr(self.mass.as_mut_ptr()), Ptr(self.share.as_mut_ptr()), Ptr(self.sum.as_mut_ptr()));
            let (net, reach) = (self.net, &self.reach);
            ids.par_chunks(128).for_each(|ch| {
                let k = ch.len();
                let mut r = vec![0f32; C * k];
                for (j, &b) in ch.iter().enumerate() { for c in 0..C { r[c * k + j] = reach[b * C + c]; } }
                let (mut m, mut e) = (vec![0f32; C * k], vec![0f32; C * k]);
                gemm(false, C, k, C, &net.mass, &r, &mut m, false);
                gemm(false, C, k, C, &net.eq, &r, &mut e, false);
                for (j, &b) in ch.iter().enumerate() {
                    let (mr, sr) = unsafe { (mp.row(b, C), sp.row(b, C)) };
                    for c in 0..C { let q = m[c * k + j]; mr[c] = q; sr[c] = if q > 1e-12 { 0.5 + 0.5 * e[c * k + j] / q } else { 0.5 }; }
                    unsafe { zp.row(b, 1)[0] = reach[b * C..(b + 1) * C].iter().sum(); }
                }
            });
        }

        /// Pot share of player p at a node with three or more live players (all in, or seeing a flop).
        fn multi_share(&self, i: usize, p: usize) -> [f32; C] {
            let nd = &self.t.nodes[i];
            let live: Vec<usize> = (0..N).filter(|&q| nd.folded >> q & 1 == 0).collect();
            let top = nd.bets.iter().cloned().fold(0.0, f32::max);
            let spr = (self.t.depth - top) / nd.bets.iter().sum::<f32>();
            let g = [1.0f32, 3.0, 8.0, 20.0, 50.0].iter().enumerate().min_by(|a, b| (a.1 / spr).ln().abs().total_cmp(&(b.1 / spr).ln().abs())).unwrap().0;
            let last = *live.iter().max_by_key(|&&q| POST[q]).unwrap();
            let raw = |q: usize| {
                let mut s = [1f32; C];
                for &o in &live { if o != q { let b = self.ridx[i][o] as usize; for c in 0..C { s[c] *= self.share[b * C + c]; } } }
                if nd.kind == K::Flop { let z = &self.realize[g][(q == last) as usize]; for c in 0..C { s[c] *= z[c]; } }
                s
            };
            let mut tot = 0.0;
            let mut mine = [0f32; C];
            for &q in &live {
                let s = raw(q);
                let b = self.ridx[i][q] as usize;
                let z = self.sum[b].max(1e-20);
                tot += (0..C).map(|c| s[c] * self.reach[b * C + c]).sum::<f32>() / z;
                if q == p { mine = s; }
            }
            // shares must add up to one pot
            for x in &mut mine { *x /= tot.max(0.05); }
            mine
        }

        /// Heads-up flops containing p: share x opponent mass, from the net.
        fn net_leaves(&self, p: usize, val: &Ptr) {
            let ids: Vec<u32> = self.flop2.iter().cloned().filter(|&i| self.t.nodes[i as usize].folded >> p & 1 == 0).collect();
            ids.par_chunks(48).for_each(|ch| {
                let k = (2 * ch.len()).next_multiple_of(16);
                let mut r = vec![0f32; C * k];
                let (mut pots, mut st) = (vec![], vec![]);
                let mut col = vec![];
                for (l, &i) in ch.iter().enumerate() {
                    let nd = &self.t.nodes[i as usize];
                    let q = (0..N).find(|&q| q != p && nd.folded >> q & 1 == 0).unwrap();
                    let me = (POST[p] > POST[q]) as usize; // 0 = out of position
                    let (bp, bq) = (self.ridx[i as usize][p] as usize, self.ridx[i as usize][q] as usize);
                    for c in 0..C { r[c * k + 2 * l + me] = self.reach[bq * C + c]; r[c * k + 2 * l + 1 - me] = self.reach[bp * C + c]; }
                    pots.push(nd.bets.iter().sum::<f32>());
                    st.push(self.t.depth - nd.bets.iter().cloned().fold(0.0, f32::max));
                    col.push(2 * l + me);
                }
                let mut o = vec![0f32; C * k];
                self.net.eval(&r, &mut o, k, &pots, &st);
                for (l, &i) in ch.iter().enumerate() {
                    let nd = &self.t.nodes[i as usize];
                    let v = unsafe { val.row(i as usize, C) };
                    let q = (0..N).find(|&q| q != p && nd.folded >> q & 1 == 0).unwrap();
                    let m = &self.mass[self.ridx[i as usize][q] as usize * C..][..C];
                    for c in 0..C { v[c] = pots[l] * (o[c * k + col[l]] + 0.5 * m[c]) - nd.bets[p] * m[c]; }
                    for x in 0..N { if x != p && x != q { let m = &self.mass[self.ridx[i as usize][x] as usize * C..][..C]; for c in 0..C { v[c] *= m[c]; } } }
                }
            });
        }

        /// Values of every node for player p, given everyone's current strategy; updates regrets if asked.
        fn pass(&mut self, p: usize, val: &mut Vec<f32>, upd: Option<(f32, f32)>) {
            let t = self.t;
            val.resize(t.nodes.len() * C, 0.0);
            let vp = Ptr(val.as_mut_ptr());
            self.net_leaves(p, &vp);
            let (rg, av) = (Ptr(self.regret.as_mut_ptr()), Ptr(self.avg.as_mut_ptr()));
            for l in (0..t.layers.len()).rev() {
                let a = t.layers[l];
                let b = if l + 1 < t.layers.len() { t.layers[l + 1] } else { t.nodes.len() };
                let this = &*self;
                (a..b).into_par_iter().with_min_len(64).for_each(|i| {
                    let nd = &t.nodes[i];
                    let v = unsafe { vp.row(i, C) };
                    let out = nd.folded >> p & 1 == 1;
                    if out && (i == 0 || t.nodes[nd.parent as usize].folded >> p & 1 == 1) { return; } // folded earlier: priced at the fold
                    if out || nd.kind != K::Act {
                        let alive = N as u32 - nd.folded.count_ones();
                        if !out && nd.kind == K::Flop && alive == 2 { return; } // already filled by the net
                        let pot: f32 = nd.bets.iter().sum();
                        if out { v.fill(-nd.bets[p]); }
                        else if nd.kind == K::Won { v.fill(pot - nd.bets[p]); }
                        else if alive == 2 {
                            let q = (0..N).find(|&q| q != p && nd.folded >> q & 1 == 0).unwrap();
                            let s = &this.share[this.ridx[i][q] as usize * C..][..C];
                            for c in 0..C { v[c] = pot * s[c] - nd.bets[p]; }
                        } else { let s = this.multi_share(i, p); for c in 0..C { v[c] = pot * s[c] - nd.bets[p]; } }
                        for q in 0..N { if q != p { let m = &this.mass[this.ridx[i][q] as usize * C..][..C]; for c in 0..C { v[c] *= m[c]; } } }
                        return;
                    }
                    v.fill(0.0);
                    let kid = |j: usize| unsafe { &*vp.row(nd.first as usize + j, C) };
                    if nd.player as usize != p { for j in 0..nd.n as usize { for (x, y) in v.iter_mut().zip(kid(j)) { *x += y; } } return; }
                    let s = nd.slot as usize;
                    for j in 0..nd.n as usize { let st = &this.strat[(s + j) * C..][..C]; for c in 0..C { v[c] += st[c] * kid(j)[c]; } }
                    if let Some((d, w)) = upd {
                        let own = &this.reach[this.ridx[i][p] as usize * C..][..C];
                        for j in 0..nd.n as usize {
                            let (r, a) = unsafe { (rg.row(s + j, C), av.row(s + j, C)) };
                            let (st, kv) = (&this.strat[(s + j) * C..][..C], kid(j));
                            for c in 0..C { r[c] = (r[c] * d + kv[c] - v[c]).max(0.0); a[c] += w * own[c] * st[c]; }
                        }
                    }
                });
            }
        }

        pub fn run(&mut self, iters: usize, mut log: impl FnMut(usize, &[f32; N])) {
            let mut val = vec![];
            for it in 1..=iters {
                let a = (it as f32).powf(1.5);
                let w = ((it as f32 - iters as f32 / 5.0).max(0.0) / iters as f32).powi(2);
                let mut ev = [0f32; N];
                for p in 0..N {
                    self.pass(p, &mut val, Some((a / (a + 1.0), w)));
                    ev[p] = (0..C).map(|c| val[c] * self.size[c] / 1326.0).sum();
                    self.push(p);
                }
                log(it, &ev);
            }
        }

        /// Average strategy into `strat`, with reaches to match.
        pub fn finish(&mut self) {
            for i in 0..self.t.nodes.len() {
                let nd = &self.t.nodes[i];
                if nd.kind != K::Act { continue; }
                let (s, na) = (nd.slot as usize, nd.n as usize);
                for c in 0..C {
                    let z: f32 = (0..na).map(|a| self.avg[(s + a) * C + c]).sum();
                    let q: f32 = (0..na).map(|a| self.regret[(s + a) * C + c]).sum();
                    for a in 0..na { self.strat[(s + a) * C + c] = if z > 1e-20 { self.avg[(s + a) * C + c] / z } else if q > 1e-12 { self.regret[(s + a) * C + c] / q } else { 1.0 / na as f32 }; }
                }
                self.spread(i);
            }
            self.columns(None);
        }
        /// Expected big blinds per hand for each seat under the average strategy.
        pub fn evs(&mut self) -> [f32; N] { let mut v = vec![]; std::array::from_fn(|p| { self.pass(p, &mut v, None); (0..C).map(|c| v[c] * self.size[c] / 1326.0).sum() }) }
        pub fn reach_at(&self, node: usize, p: usize) -> &[f32] { &self.reach[self.ridx[node][p] as usize * C..][..C] }

        /// Keep a decision if the seat to act could get there with some hand at least `eps` of the time.
        pub fn export(&self, eps: f32) -> Vec<u8> {
            let t = self.t;
            let mut o = b"RRP7".to_vec();
            o.extend(t.depth.to_le_bytes());
            o.extend((t.nodes.len() as u32).to_le_bytes());
            let mut bm = vec![0u8; t.nodes.len().div_ceil(8)];
            let mut body = vec![];
            for i in 0..t.nodes.len() {
                let nd = &t.nodes[i];
                if nd.kind != K::Act { continue; }
                let own = self.reach_at(i, nd.player as usize);
                if (0..C).all(|c| own[c] * 1326.0 / self.size[c] < eps) { continue; }
                bm[i / 8] |= 1 << (i % 8);
                for a in 0..nd.n as usize - 1 { for c in 0..C { body.push((self.strat[(nd.slot as usize + a) * C + c] * 255.0).round() as u8); } }
            }
            o.extend(bm);
            o.extend(body);
            o
        }
    }
}
#[allow(unused)]
fn _h(_: &Hands) {}
