//! Three or more players. `Street` solves one betting round for k live players;
//! `Brain` runs a whole hand: preflop from the 6-seat table, then `Street` while three or more
//! players remain, then the heads-up engine once two are left.
//!
//! It is one brain per table, not per seat: strategies depend only on public information, and a
//! seat's own cards are used only to pick its action from its own strategy.
use crate::{blas::gemm, bot::*, cards::*, net::*, pre6, solver, terminal::*, tree::{Act, Kind, Spec, Tree}};

#[derive(Clone, Copy, PartialEq, Debug)]
enum K { Act, Won, Show, Leaf }

struct Node { kind: K, player: u8, folded: u8, first: u32, n: u8, act: Act, bets: [i32; 6], slot: u32 }

pub struct Street {
    k: usize, pot: i32, stack: i32, river: bool, nodes: Vec<Node>, slots: usize,
    n: usize, ridx: Vec<[u32; 6]>, reach: Vec<f32>, mass: Vec<f32>, share: Vec<f32>, sum: Vec<f32>,
    regret: Vec<f32>, strat: Vec<f32>, avg: Vec<f32>, owner: Vec<u8>,
}

struct St { turn: usize, left: usize, last_raise: i32, depth: usize, hist: Option<usize> }

impl Street {
    /// `ranges`: local hand weights for the k live players in acting order.
    fn new(k: usize, pot: i32, stack: i32, bb: i32, h: &Hands, ranges: &[Vec<f32>], sizes: &[Vec<f32>], max_raises: usize, history: &[Act]) -> Street {
        let river = h.board.len() == 5;
        let mut nodes = vec![Node { kind: K::Act, player: 0, folded: 0, first: 0, n: 0, act: Act::Call, bets: [0; 6], slot: 0 }];
        let mut slots = 0;
        let mut q = std::collections::VecDeque::from([(0usize, St { turn: 0, left: k, last_raise: bb, depth: 0, hist: Some(0) })]);
        while let Some((id, st)) = q.pop_front() {
            let (fold, bets) = (nodes[id].folded, nodes[id].bets);
            let mut p = st.turn % k;
            while fold >> p & 1 == 1 { p = (p + 1) % k; }
            let top = *bets.iter().max().unwrap();
            let cp = pot + bets.iter().sum::<i32>() + top - bets[p]; // pot after a call
            let forced = st.hist.and_then(|i| history.get(i)).copied();
            let mut acts = vec![];
            if top > bets[p] { acts.push(Act::Fold); }
            acts.push(Act::Call);
            if top < stack && (st.depth < max_raises || matches!(forced, Some(Act::Bet(_)))) {
                let min = top + st.last_raise;
                let mut b: Vec<i32> = sizes[st.depth.min(sizes.len() - 1)].iter().map(|f| (top + (f * cp as f32) as i32).max(min)).map(|x| if x as f32 > 0.7 * stack as f32 { stack } else { x }).collect();
                if (stack as f32) < 2.5 * cp as f32 { b.push(stack); }
                if let Some(Act::Bet(x)) = forced { if !b.contains(&x) { b.retain(|&y| (y - x).abs() as f32 > 0.25 * (x - top) as f32); b.push(x); } }
                b.sort();
                b.dedup();
                acts.extend(b.into_iter().map(Act::Bet));
            }
            let first = nodes.len() as u32;
            nodes[id].player = p as u8;
            nodes[id].first = first;
            nodes[id].n = acts.len() as u8;
            nodes[id].slot = slots as u32;
            slots += acts.len();
            for a in acts {
                let (mut f, mut b) = (fold, bets);
                let live = k - fold.count_ones() as usize;
                let hist = st.hist.filter(|&i| history.get(i) == Some(&a)).map(|i| i + 1);
                let mut nx = St { turn: p + 1, left: st.left - 1, last_raise: st.last_raise, depth: st.depth, hist };
                match a {
                    Act::Fold => f |= 1 << p,
                    Act::Call => b[p] = top,
                    Act::Bet(x) => { b[p] = x; nx.left = live - 1; nx.last_raise = (x - top).max(st.last_raise); nx.depth += 1; }
                }
                let alive = k - f.count_ones() as usize;
                let done = nx.left == 0;
                let allin = *b.iter().max().unwrap() >= stack;
                let kind = if alive == 1 { K::Won } else if done && (river || allin) { K::Show } else if done { K::Leaf } else { K::Act };
                let i = nodes.len();
                nodes.push(Node { kind, player: 0, folded: f, first: 0, n: 0, act: a, bets: b, slot: 0 });
                if kind == K::Act { q.push_back((i, nx)); }
            }
        }
        let n = h.n;
        let mut ridx = vec![[0u32; 6]; nodes.len()];
        for (p, x) in ridx[0].iter_mut().enumerate() { *x = p as u32; }
        let mut owner: Vec<u8> = (0..k as u8).collect();
        for i in 0..nodes.len() {
            if nodes[i].kind != K::Act { continue; }
            for j in 0..nodes[i].n as usize {
                let c = nodes[i].first as usize + j;
                ridx[c] = ridx[i];
                ridx[c][nodes[i].player as usize] = (k + nodes[i].slot as usize + j) as u32;
                owner.push(nodes[i].player);
            }
        }
        let nb = k + slots;
        let mut reach = vec![0f32; nb * n];
        for p in 0..k { reach[p * n..(p + 1) * n].copy_from_slice(&ranges[p]); }
        Street { k, pot, stack, river, slots, n, ridx, reach, mass: vec![0.0; nb * n], share: vec![0.0; nb * n], sum: vec![0.0; nb], regret: vec![0.0; slots * n], strat: vec![0.0; slots * n], avg: vec![0.0; slots * n], owner, nodes }
    }

    fn rematch(&mut self, p: usize, from_avg: bool) {
        let n = self.n;
        for i in 0..self.nodes.len() {
            let nd = &self.nodes[i];
            if nd.kind != K::Act || nd.player as usize != p { continue; }
            let (s, na) = (nd.slot as usize, nd.n as usize);
            let src: &[f32] = if from_avg { &self.avg } else { &self.regret };
            let mut z = vec![0f32; n];
            for a in 0..na { for (x, y) in z.iter_mut().zip(&src[(s + a) * n..(s + a + 1) * n]) { *x += y; } }
            for a in 0..na { for c in 0..n { self.strat[(s + a) * n + c] = if z[c] > 1e-20 { src[(s + a) * n + c] / z[c] } else { 1.0 / na as f32 }; } }
            let from = self.ridx[i][p] as usize;
            for a in 0..na {
                let (lo, hi) = self.reach.split_at_mut((self.k + s + a) * n);
                for ((d, &x), &y) in hi[..n].iter_mut().zip(&lo[from * n..(from + 1) * n]).zip(&self.strat[(s + a) * n..(s + a + 1) * n]) { *d = x * y; }
            }
        }
    }

    /// Mass and share of the pot against each of player p's possible ranges.
    fn columns(&mut self, p: usize, c: &StreetCtx) {
        let n = self.n;
        let ids: Vec<usize> = (0..self.owner.len()).filter(|&b| self.owner[b] as usize == p).collect();
        for ch in ids.chunks(64) {
            let k = ch.len().next_multiple_of(16);
            let mut r = vec![0f32; n * k];
            for (j, &b) in ch.iter().enumerate() { for i in 0..n { r[i * k + j] = self.reach[b * n + i]; } }
            let (mut m, mut e) = (vec![0f32; n * k], vec![0f32; n * k]);
            compat(&c.h, &r, &mut m, k);
            match &c.sd { Some(sd) => showdown(&c.h, sd, &r, &mut e, k), None => gemm(false, n, k, n, &c.eq, &r, &mut e, false) }
            for (j, &b) in ch.iter().enumerate() {
                for i in 0..n { let q = m[i * k + j].max(0.0); self.mass[b * n + i] = q; self.share[b * n + i] = if q > 1e-9 { (0.5 + 0.5 * e[i * k + j] / q).clamp(0.0, 1.0) } else { 0.5 }; }
                self.sum[b] = self.reach[b * n..(b + 1) * n].iter().sum();
            }
        }
    }

    /// Pot share for p when several players are still in: product of pairwise shares, scaled so all shares add to one.
    fn shares(&self, i: usize, p: usize) -> Vec<f32> {
        let (n, nd) = (self.n, &self.nodes[i]);
        let live: Vec<usize> = (0..self.k).filter(|&q| nd.folded >> q & 1 == 0).collect();
        let spr = (self.stack - nd.bets.iter().max().unwrap()) as f32 / (self.pot + nd.bets.iter().sum::<i32>()) as f32;
        let one = |q: usize| {
            let mut s = vec![1f32; n];
            for &o in &live { if o != q { let b = self.ridx[i][o] as usize; for (x, y) in s.iter_mut().zip(&self.share[b * n..(b + 1) * n]) { *x *= y; } } }
            if nd.kind == K::Leaf {
                // acting later is worth more, and more so with money behind
                let at = live.iter().position(|&x| x == q).unwrap() as f32 / (live.len() - 1) as f32;
                let f = 1.0 + (0.24 * at - 0.12) * (spr / 4.0).min(1.0);
                for x in &mut s { *x *= f; }
            }
            s
        };
        let mine = one(p);
        if self.river && nd.kind == K::Show { return mine; }
        let mut tot = 0.0;
        for &q in &live {
            let b = self.ridx[i][q] as usize;
            let s = if q == p { mine.clone() } else { one(q) };
            tot += s.iter().zip(&self.reach[b * n..(b + 1) * n]).map(|(a, b)| a * b).sum::<f32>() / self.sum[b].max(1e-20);
        }
        mine.into_iter().map(|x| x / tot.max(0.1)).collect()
    }

    fn pass(&mut self, p: usize, net: Option<&NetCtx>, c: &StreetCtx, val: &mut [f32], upd: Option<(f32, f32)>) {
        let (n, scale) = (self.n, self.pot as f32);
        // two players left at the end of the street: ask the heads-up net
        if let Some(net) = net {
            let ids: Vec<usize> = (0..self.nodes.len()).filter(|&i| { let nd = &self.nodes[i]; nd.kind == K::Leaf && nd.folded >> p & 1 == 0 && self.k as u32 - nd.folded.count_ones() == 2 }).collect();
            for ch in ids.chunks(32) {
                let k = (2 * ch.len()).next_multiple_of(16);
                let mut r = vec![0f32; n * k];
                let (mut pots, mut st, mut col) = (vec![], vec![], vec![]);
                for (l, &i) in ch.iter().enumerate() {
                    let nd = &self.nodes[i];
                    let q = (0..self.k).find(|&q| q != p && nd.folded >> q & 1 == 0).unwrap();
                    let me = (p > q) as usize;
                    let (bp, bq) = (self.ridx[i][p] as usize, self.ridx[i][q] as usize);
                    for h in 0..n { r[h * k + 2 * l + me] = self.reach[bq * n + h]; r[h * k + 2 * l + 1 - me] = self.reach[bp * n + h]; }
                    pots.push((self.pot + nd.bets.iter().sum::<i32>()) as f32);
                    st.push((self.stack - nd.bets.iter().max().unwrap()) as f32);
                    col.push((2 * l + me, q));
                }
                let mut o = vec![0f32; n * k];
                net.eval(&c.h, &c.eq, &r, &mut o, k, &pots, &st, 0, &mut Default::default());
                for (l, &i) in ch.iter().enumerate() {
                    let (j, q) = col[l];
                    let m = &self.mass[self.ridx[i][q] as usize * n..];
                    let v = &mut val[i * n..(i + 1) * n];
                    for h in 0..n { v[h] = (pots[l] * (o[h * k + j] + 0.5 * m[h]) - self.nodes[i].bets[p] as f32 * m[h]) / scale; }
                    for x in 0..self.k { if x != p && x != q { let m = &self.mass[self.ridx[i][x] as usize * n..]; for h in 0..n { v[h] *= m[h]; } } }
                }
            }
        }
        for i in (0..self.nodes.len()).rev() {
            let nd = &self.nodes[i];
            let out = nd.folded >> p & 1 == 1;
            let (lo, hi) = val.split_at_mut((i + 1) * n);
            let v = &mut lo[i * n..];
            if out || nd.kind != K::Act {
                if !out && nd.kind == K::Leaf && net.is_some() && self.k as u32 - nd.folded.count_ones() == 2 { continue; }
                let pot = (self.pot + nd.bets.iter().sum::<i32>()) as f32;
                let bet = nd.bets[p] as f32;
                if out { v.fill(-bet / scale); }
                else if nd.kind == K::Won { v.fill((pot - bet) / scale); }
                else { for (x, s) in v.iter_mut().zip(self.shares(i, p)) { *x = (pot * s - bet) / scale; } }
                for q in 0..self.k { if q != p { let m = &self.mass[self.ridx[i][q] as usize * n..]; for h in 0..n { v[h] *= m[h]; } } }
                continue;
            }
            let (f, na, s) = (nd.first as usize, nd.n as usize, nd.slot as usize);
            let kid = |j: usize| &hi[(f + j - i - 1) * n..(f + j - i) * n];
            v.fill(0.0);
            if nd.player as usize != p { for j in 0..na { for (x, y) in v.iter_mut().zip(kid(j)) { *x += y; } } continue; }
            for j in 0..na { for ((x, y), z) in v.iter_mut().zip(kid(j)).zip(&self.strat[(s + j) * n..]) { *x += y * z; } }
            if let Some((d, w)) = upd {
                let own = self.ridx[i][p] as usize * n;
                for j in 0..na {
                    let kv = kid(j);
                    for h in 0..n {
                        let r = &mut self.regret[(s + j) * n + h];
                        *r = (*r * d + kv[h] - v[h]).max(0.0);
                        self.avg[(s + j) * n + h] += w * self.reach[own + h] * self.strat[(s + j) * n + h];
                    }
                }
            }
        }
    }

    fn run(&mut self, iters: usize, net: Option<&NetCtx>, c: &StreetCtx) {
        for p in 0..self.k { self.rematch(p, false); self.columns(p, c); }
        let mut val = vec![0f32; self.nodes.len() * self.n];
        for it in 1..=iters {
            let a = (it as f32).powf(1.5);
            let w = ((it as f32 - iters as f32 / 4.0).max(0.0) / iters as f32).powi(2);
            for p in 0..self.k {
                self.pass(p, net, c, &mut val, Some((a / (a + 1.0), w)));
                self.rematch(p, false);
                self.columns(p, c);
            }
        }
        for p in 0..self.k { self.rematch(p, true); }
    }
    fn walk(&self, hist: &[Act]) -> Option<Vec<usize>> {
        let mut v = vec![0usize];
        for a in hist {
            let nd = &self.nodes[*v.last().unwrap()];
            if nd.kind != K::Act { return None; }
            v.push((0..nd.n as usize).map(|j| nd.first as usize + j).find(|&c| self.nodes[c].act == *a)?);
        }
        Some(v)
    }
}

/// How hard to think with three or more players.
#[derive(Clone)]
pub struct MultiCfg { pub iters: [usize; 3], pub fine: bool }

/// The solution of the current betting round.
enum Round<'a> { Duo(Box<Hand<'a>>), Ring(Street) }

pub struct Brain<'a> {
    nets: &'a Nets, cfg: &'a Cfg, sh: &'a Shared, tables: Vec<&'a pre6::Table>, pub mc: MultiCfg,
    pub n: usize, sb: i32, bb: i32,
    /// chips each seat started the hand with; seats 0..n in preflop order (n-2 small blind, n-1 big blind)
    start: Vec<i32>,
    pub board: Vec<u8>,
    folded: Vec<bool>, bets: Vec<i32>, prior: Vec<i32>,
    /// this street's actions as (seat, action); a bet is the street total really put in
    hist: Vec<(usize, Act)>, pre_hist: Vec<(usize, Act)>,
    /// ranges at the start of this street (after the flop)
    range: Vec<Vec<f32>>,
    ctx: Option<std::rc::Rc<StreetCtx>>,
    round: Option<(i32, Round<'a>)>, // effective stack it was solved for
    pub last: Vec<(Act, f32)>,
}

impl<'a> Brain<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(nets: &'a Nets, cfg: &'a Cfg, sh: &'a Shared, tables: Vec<&'a pre6::Table>, mc: MultiCfg, start: Vec<i32>, sb: i32, bb: i32) -> Self {
        let n = start.len();
        assert!((3..=6).contains(&n) && !tables.is_empty());
        let mut bets = vec![0; n];
        bets[n - 2] = sb.min(start[n - 2]);
        bets[n - 1] = bb.min(start[n - 1]);
        Brain { nets, cfg, sh, tables, mc, n, sb, bb, board: vec![], folded: vec![false; n], bets, prior: vec![0; n], hist: vec![], pre_hist: vec![], range: vec![vec![1.0 / 1326.0; 1326]; n], ctx: None, round: None, last: vec![], start }
    }
    fn behind(&self, s: usize) -> i32 { self.start[s] - self.prior[s] - self.bets[s] }
    fn live(&self) -> Vec<usize> { (0..self.n).filter(|&s| !self.folded[s]).collect() }
    /// Players who could still bet when this street began, first to act first (small blind first, button last).
    fn order(&self) -> Vec<usize> {
        let mut v: Vec<usize> = (0..self.n).filter(|&s| self.start[s] > self.prior[s] && !(self.folded[s] && !self.hist.iter().any(|h| h.0 == s))).collect();
        v.sort_by_key(|&s| (s + 2) % self.n);
        v
    }
    /// The most this seat can win from, or lose to, any one opponent.
    fn effective(&self, s: usize) -> i32 { let m = self.live().into_iter().filter(|&q| q != s).map(|q| self.start[q]).max().unwrap_or(0); self.start[s].min(m) }

    /// Record an action: a bet carries the seat's real street total, which may be all in for less than a full raise.
    pub fn apply(&mut self, s: usize, a: Act) {
        self.hist.push((s, a));
        match a {
            Act::Fold => self.folded[s] = true,
            Act::Call => { let top = (*self.bets.iter().max().unwrap()).max(if self.board.is_empty() { self.bb } else { 0 }); self.bets[s] = top.min(self.start[s] - self.prior[s]); }
            Act::Bet(x) => self.bets[s] = x,
        }
    }

    // ------------------------------------------------------------------ before the flop

    fn table(&self, chips: i32) -> &'a pre6::Table {
        let d = (chips as f32 / self.bb as f32).max(1.0);
        self.tables.iter().min_by(|a, b| (a.tree.depth / d).ln().abs().total_cmp(&(b.tree.depth / d).ln().abs())).unwrap()
    }

    /// Follow the hand down a table: node reached (None once off it), ranges, and the last raise if its size was strange.
    #[allow(clippy::type_complexity)]
    fn replay(&self, t: &pre6::Table, hist: &[(usize, Act)], until: Option<usize>) -> (Option<usize>, Vec<Vec<f32>>, Option<(usize, Vec<f32>, Vec<i32>, i32, i32)>) {
        let (tr, n) = (&t.tree, self.n);
        let mut node = Some(0);
        for _ in 0..6 - n { node = tr.child(node.unwrap(), b'f'); }
        let mut rg = vec![vec![1.0 / 1326.0; 1326]; n];
        let mut bets = vec![0; n];
        bets[n - 2] = self.sb.min(self.start[n - 2]);
        bets[n - 1] = self.bb.min(self.start[n - 1]);
        let (mut odd, mut last) = (None, self.bb);
        // the table still expects moves from players who are already all in: pass over them
        let skip = |node: &mut Option<usize>, seat: usize| for _ in 0..8 {
            let Some(i) = *node else { return };
            if tr.nodes[i].kind != pre6::K::Act || tr.nodes[i].player as usize == 6 - n + seat { return; }
            *node = tr.child(i, b'c').or(tr.child(i, b'f'));
        };
        for &(s, a) in hist {
            skip(&mut node, s);
            let top = (*bets.iter().max().unwrap()).max(self.bb);
            let before = rg[s].clone();
            let mut planned = 3.0;
            let key = match a { Act::Fold => b'f', Act::Call => b'c', Act::Bet(x) => if x > top { b'r' } else { b'c' } };
            if let Some(i) = node.filter(|&i| tr.nodes[i].kind == pre6::K::Act) {
                let nd = &tr.nodes[i];
                if let (Some(pr), Some(j)) = (t.probs(i), (0..nd.n as usize).find(|&j| nd.acts[j] == key)) {
                    // a floor keeps surprising hands possible: people do odd things
                    if a != Act::Fold { for (k, x) in rg[s].iter_mut().enumerate() { *x *= pr[j][self.nets.pre.cls[k] as usize].max(0.004); } crate::ranges::normalise(&mut rg[s]); }
                }
                let high = |b: &[f32; 6]| b.iter().cloned().fold(0.0, f32::max);
                if let Some(c) = tr.child(i, b'r') { planned = high(&tr.nodes[c].bets) / high(&nd.bets).max(1.0); }
                // more callers than the table allows: carry on as if this one had folded
                node = tr.child(i, key).or(if key == b'c' { tr.child(i, b'f') } else { None });
            } else { node = None; }
            match a {
                Act::Bet(x) => {
                    if x > top {
                        let r = (x as f32 / top as f32 - 1.0) / (planned - 1.0).max(0.1);
                        odd = if (0.62..=1.6).contains(&r) { None } else { Some((s, before, bets.clone(), x, last)) };
                        last = last.max(x - top);
                    }
                    bets[s] = x;
                }
                Act::Call => bets[s] = top.min(self.start[s]),
                Act::Fold => {}
            }
        }
        if let Some(s) = until { skip(&mut node, s); }
        (node, rg, odd)
    }

    fn preflop(&self, s: usize) -> (Vec<Act>, Vec<Vec<f32>>) {
        let eff = self.effective(s);
        let t = self.table(eff);
        let (node, rg, odd) = self.replay(t, &self.hist, Some(s));
        let top = (*self.bets.iter().max().unwrap()).max(self.bb);
        if odd.is_none() {
            if let Some(i) = node.filter(|&i| t.tree.nodes[i].kind == pre6::K::Act && t.tree.nodes[i].player as usize == 6 - self.n + s) {
                if let Some(pr) = t.probs(i) {
                    let nd = &t.tree.nodes[i];
                    let mut b = [0f32; 6];
                    let mut fold = (0..6 - self.n).fold(0u8, |m, i| m | 1 << i);
                    for q in 0..self.n { b[6 - self.n + q] = self.bets[q] as f32 / self.bb as f32; if self.folded[q] { fold |= 1 << (6 - self.n + q); } }
                    let depth = eff as f32 / self.bb as f32;
                    let to = pre6::raise_to(nd.level, 6 - self.n + s, &b, fold, depth);
                    let x = if to >= depth { eff } else { (to * self.bb as f32 / 10.0).round() as i32 * 10 };
                    let acts = nd.acts[..nd.n as usize].iter().map(|k| match k { b'f' => Act::Fold, b'c' => Act::Call, _ => Act::Bet(x) }).collect();
                    return (acts, pr.iter().map(|v| self.nets.pre.spread(v)).collect());
                }
            }
        }
        self.duel(s, top, eff, &rg, &odd)
    }

    /// Off the table (a strange raise size, or a pruned line): solve it as a duel with the last raiser,
    /// everyone else's chips dead, with the raiser's real size in the tree.
    #[allow(clippy::type_complexity)]
    fn duel(&self, s: usize, top: i32, eff: i32, rg: &[Vec<f32>], odd: &Option<(usize, Vec<f32>, Vec<i32>, i32, i32)>) -> (Vec<Act>, Vec<Vec<f32>>) {
        let pre = &self.nets.pre;
        let (r, r_range, bets0, hist, lr) = match odd {
            Some((q, g, b, x, l)) if *q != s && !self.folded[*q] => (*q, g.clone(), b.clone(), vec![Act::Bet((*x).min(eff))], *l),
            _ => { let q = self.live().into_iter().filter(|&q| q != s).max_by_key(|&q| (self.bets[q], self.start[q])).unwrap(); (q, rg[q].clone(), self.bets.clone(), vec![], self.bb) }
        };
        let after = |q: usize| (q + 2) % self.n;
        let me = (after(s) > after(r)) as usize;
        let mut b2 = [0; 2];
        b2[me] = self.bets[s].min(eff);
        b2[1 - me] = bets0[r].min(eff);
        let dead: i32 = (0..self.n).filter(|&q| q != s && q != r).map(|q| self.bets[q]).sum();
        let sp = Spec { pot: dead, stack: eff, bets: b2, first: if hist.is_empty() { me } else { 1 - me } as u8, min_bet: self.bb, river: false, sizes: vec![vec![1.0], vec![0.9], vec![0.8]], allin: true, history: hist.clone(), max_raises: 4, guest: None, mid: Some(if hist.is_empty() && top <= self.bb { self.bb } else { lr }), narrow: None, shallow: f32::MAX };
        let t = Tree::build(&sp);
        let (h, ctx) = (PreNet::hands169(), NetCtx::Preflop(pre));
        let mut cl = [pre.to_classes(&rg[s]), pre.to_classes(&r_range)];
        if me == 1 { cl.swap(0, 1); }
        let mut sv = solver::Solver::new(&t, pre.board(&h, &ctx), sp.stack, &cl[0], &cl[1]);
        sv.every = 2;
        sv.run(solver::Opts::n(150));
        sv.eval_average();
        let mut node = 0;
        for a in &hist { match t.child(node, *a) { Some(c) => node = c, None => return (vec![Act::Call], vec![vec![1.0; 1326]]) } }
        if let Kind::Act { first, n, .. } = t.nodes[node].kind {
            let acts: Vec<Act> = (0..n as usize).map(|j| t.nodes[first as usize + j].act).collect();
            let pol = (0..n as usize).map(|a| pre.spread(sv.strat_at(node, a))).collect();
            return (acts, pol);
        }
        (vec![Act::Call], vec![vec![1.0; 1326]])
    }

    // ------------------------------------------------------------------ after the flop

    /// This street's actions the way a solver tree for `order` with effective stack `eff` sees them:
    /// bets are capped, and players already all in are passed over with a call.
    fn tree_history(&self, order: &[usize], eff: i32, until: Option<usize>) -> Vec<Act> {
        let (mut v, mut at, mut top, mut out) = (vec![], 0usize, 0i32, vec![false; order.len()]);
        let skip = |at: &mut usize, seat: usize, v: &mut Vec<Act>, out: &[bool]| for _ in 0..12 {
            while out[*at % order.len()] { *at += 1; }
            if order[*at % order.len()] == seat { return; }
            v.push(Act::Call);
            *at += 1;
        };
        for &(s, a) in &self.hist {
            skip(&mut at, s, &mut v, &out);
            match a {
                Act::Fold => { v.push(Act::Fold); out[at % order.len()] = true; }
                Act::Bet(x) if x.min(eff) > top => { top = x.min(eff); v.push(Act::Bet(top)); }
                _ => v.push(Act::Call),
            }
            at += 1;
        }
        if let Some(s) = until { skip(&mut at, s, &mut v, &out); }
        v
    }

    fn solve(&mut self, s: usize, until: Option<usize>) {
        let eff = self.effective(s) - self.prior[s];
        let order = self.order();
        let hist = self.tree_history(&order, eff, until);
        let c = self.ctx.clone().unwrap();
        // chips already in; a player all in on an earlier street will win their share of what they can reach
        let passive = self.live().iter().filter(|&&q| self.start[q] == self.prior[q]).count();
        let total: i32 = self.prior.iter().sum();
        let reach: i32 = if passive > 0 { let cap = self.live().iter().filter(|&&q| self.start[q] == self.prior[q]).map(|&q| self.prior[q]).max().unwrap(); self.prior.iter().map(|&p| p.min(cap)).sum() } else { 0 };
        let pot = (total - (reach as f32 * passive as f32 / (passive + 2) as f32) as i32).max(self.bb);
        let fresh = !matches!(&self.round, Some((e, _)) if *e == eff);
        if order.len() == 2 {
            if fresh {
                let r = [self.range[order[0]].clone(), self.range[order[1]].clone()];
                self.round = Some((eff, Round::Duo(Box::new(Hand::postflop(self.nets, self.cfg, 0, &self.board, r, pot, eff, self.bb)))));
            }
            if let Some((_, Round::Duo(h))) = self.round.as_mut() { h.hist = hist; if !h.all_in_called() || until.is_some() { h.ponder(self.sh); } }
            return;
        }
        if let (false, Some((_, Round::Ring(st)))) = (fresh, &self.round) { if st.walk(&hist).is_some() { return; } }
        let k = order.len();
        let rg: Vec<Vec<f32>> = order.iter().map(|&s| { let mut v: Vec<f32> = c.h.idx.iter().map(|&i| self.range[s][i as usize]).collect(); crate::ranges::normalise(&mut v); v }).collect();
        let (sizes, mr): (Vec<Vec<f32>>, usize) = match (k, self.mc.fine) { (3, true) => (vec![vec![0.4, 0.9], vec![0.9]], 2), (3, false) => (vec![vec![0.6], vec![0.9]], 2), (4, _) => (vec![vec![0.6], vec![0.9]], 2), _ => (vec![vec![0.6]], 1) };
        let mut st = Street::new(k, pot, eff, self.bb, &c.h, &rg, &sizes, mr, &hist);
        let bound = match self.board.len() { 3 => Some(NetCtx::Board(self.nets.flop.bind(&c.h))), 4 => Some(NetCtx::Board(self.nets.turn.bind(&c.h))), _ => None };
        st.run(self.mc.iters[self.board.len() - 3], bound.as_ref(), &c);
        self.round = Some((eff, Round::Ring(st)));
    }

    fn postflop(&mut self, s: usize) -> (Vec<Act>, Vec<Vec<f32>>) {
        self.solve(s, Some(s));
        let order = self.order();
        let (eff, sh) = (self.effective(s) - self.prior[s], self.sh);
        let hist = self.tree_history(&order, eff, Some(s));
        let idx = self.ctx.as_ref().unwrap().h.idx.clone();
        let full = |v: &[f32]| { let mut o = vec![0f32; 1326]; for (i, &j) in idx.iter().enumerate() { o[j as usize] = v[i]; } o };
        match self.round.as_mut() {
            Some((_, Round::Duo(h))) => {
                h.me = (order[1] == s) as usize;
                let (acts, pol) = h.policy(sh);
                let n = idx.len();
                (acts.clone(), (0..acts.len()).map(|a| full(&pol[a * n..(a + 1) * n])).collect())
            }
            Some((_, Round::Ring(st))) => {
                let nd = &st.nodes[*st.walk(&hist).unwrap().last().unwrap()];
                ((0..nd.n as usize).map(|j| st.nodes[nd.first as usize + j].act).collect(), (0..nd.n as usize).map(|a| full(&st.strat[(nd.slot as usize + a) * st.n..(nd.slot as usize + a + 1) * st.n])).collect())
            }
            None => unreachable!(),
        }
    }

    /// Everyone has acted: move chips in, update ranges, deal.
    pub fn next_street(&mut self, cards: &[u8]) {
        let live = self.live();
        let can = live.iter().filter(|&&s| self.behind(s) > 0).count();
        if self.board.is_empty() {
            self.pre_hist = self.hist.clone();
            let mut st: Vec<i32> = live.iter().map(|&s| self.start[s]).collect();
            st.sort();
            self.range = self.replay(self.table(st[st.len().saturating_sub(2)]), &self.pre_hist, None).1;
        } else if can > 1 {
            // ranges after this street, from its solution
            let deep = *live.iter().max_by_key(|&&s| self.start[s]).unwrap();
            self.solve(deep, None);
            let (order, eff) = (self.order(), self.effective(deep) - self.prior[deep]);
            let hist = self.tree_history(&order, eff, None);
            let idx = self.ctx.as_ref().unwrap().h.idx.clone();
            let new: Vec<(usize, Vec<f32>)> = match self.round.as_mut() {
                Some((_, Round::Duo(h))) => { h.hist = hist; let r = h.ranges_full(self.sh); order.iter().cloned().zip(r).collect() }
                Some((_, Round::Ring(st))) => match st.walk(&hist) {
                    Some(p) => { let end = *p.last().unwrap(); order.iter().enumerate().map(|(k, &s)| { let b = st.ridx[end][k] as usize; let mut v = vec![0f32; 1326]; for (i, &j) in idx.iter().enumerate() { v[j as usize] = st.reach[b * st.n + i]; } (s, v) }).collect() }
                    None => vec![],
                },
                None => vec![],
            };
            for (s, v) in new { if !self.folded[s] && v.iter().sum::<f32>() > 1e-9 { self.range[s] = v; } }
        }
        for s in 0..self.n { self.prior[s] += self.bets[s]; self.bets[s] = 0; }
        self.board.extend(cards);
        self.hist.clear();
        self.round = None;
        for r in &mut self.range { for (i, &(a, b)) in combos().iter().enumerate() { if self.board.contains(&a) || self.board.contains(&b) { r[i] = 0.0; } } crate::ranges::normalise(r); }
        self.ctx = Some(std::rc::Rc::new(Hand::context(&self.board)));
    }

    /// Everyone else is all in: calling ends the betting, so it is a plain question of equity in each pot.
    fn showdown_call(&self, s: usize, hole: (u8, u8)) -> bool {
        let me = combo_index(hole.0, hole.1);
        let rg = if self.board.is_empty() { self.replay(self.table(self.effective(s)), &self.hist, None).1 } else { self.range.clone() };
        // chance of beating each live opponent on its own; independence is close enough here
        let beat: Vec<(usize, f64)> = self.live().into_iter().filter(|&q| q != s).map(|q| {
            let e = match &self.ctx { None => { let (mut a, mut z) = (0f64, 0f64); for (i, &w) in rg[q].iter().enumerate() { let c = combos()[i]; if w == 0.0 || c.0 == hole.0 || c.0 == hole.1 || c.1 == hole.0 || c.1 == hole.1 { continue; } a += (w * self.sh.eq_pre[me * 1326 + i]) as f64; z += w as f64; } a / z.max(1e-12) }
                Some(c) => c.versus(hole, &rg[q]) };
            (q, 0.5 + 0.5 * e)
        }).collect();
        let put = |q: usize| self.prior[q] + self.bets[q];
        let mine = put(s);
        let cap = self.start[s].min(beat.iter().map(|b| put(b.0)).max().unwrap());
        let (mut ev, mut done) = (0f64, 0);
        let mut levels: Vec<i32> = beat.iter().map(|b| put(b.0).min(cap)).chain([cap]).collect();
        levels.sort();
        levels.dedup();
        for l in levels {
            let size: i32 = (0..self.n).map(|q| ((if q == s { cap } else { put(q) }).min(l) - done).max(0)).sum();
            ev += size as f64 * beat.iter().filter(|b| put(b.0) >= l).map(|b| b.1).product::<f64>();
            done = l;
        }
        ev > (cap - mine) as f64
    }

    /// Choose for seat `s` holding `hole`. Bets come back as street totals within what the seat has.
    pub fn choose(&mut self, s: usize, hole: (u8, u8), rng: &mut Rng) -> Act {
        let top = (*self.bets.iter().max().unwrap()).max(if self.board.is_empty() { self.bb } else { 0 });
        let others = self.live().into_iter().filter(|&q| q != s && self.behind(q) > 0).count();
        if others == 0 {
            let a = if top <= self.bets[s] || self.showdown_call(s, hole) { Act::Call } else { Act::Fold };
            self.last = vec![(a, 1.0)];
            return a;
        }
        let (acts, pol) = if self.board.is_empty() { self.preflop(s) } else { self.postflop(s) };
        let i = combo_index(hole.0, hole.1);
        let mut p: Vec<f32> = pol.iter().map(|v| if v[i] < self.cfg.purify { 0.0 } else { v[i] }).collect();
        let z: f32 = p.iter().sum();
        for x in &mut p { *x = if z > 0.0 { *x / z } else { 1.0 / acts.len() as f32 }; }
        self.last = acts.iter().cloned().zip(p.iter().cloned()).collect();
        let mut u = rng.f();
        for (a, x) in &self.last { if u < *x { return *a; } u -= x; }
        self.last.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0
    }

    /// Solve the current street ahead of time, for whoever acts next.
    pub fn ponder(&mut self, s: usize) { if !self.board.is_empty() && self.live().iter().filter(|&&q| self.behind(q) > 0).count() > 1 { self.solve(s, Some(s)); } }

    /// Catch up with a list of events: "2b250;0f;1c;/;1k" - seat then action (b = street total), "/" deals the next card(s).
    pub fn sync(&mut self, ev: &str, seen: &mut usize, board: &[u8]) {
        for (k, e) in ev.split(';').filter(|e| !e.is_empty()).enumerate() {
            if k < *seen { continue; }
            if e == "/" { let k = self.board.len(); self.next_street(&board[k..if k == 0 { 3 } else { k + 1 }]); }
            else {
                let s = (e.as_bytes()[0] - b'0') as usize;
                self.apply(s, match e.as_bytes()[1] { b'f' => Act::Fold, b'b' => Act::Bet(e[2..].parse().unwrap()), _ => Act::Call });
            }
            *seen = k + 1;
        }
    }
}
