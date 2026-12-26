//! A learned model of one opponent: P(action | hand, public situation). Trained by train/oppmodel.py.
use crate::{cards::Hands, feat, net::{load_tensors, take_linear, Linear}, tree::*};

const SIZES: [f32; 6] = [0.35, 0.5, 0.75, 1.0, 1.4, 2.0];
const NA: usize = SIZES.len() + 3;
const NP: usize = 24;

pub struct OppModel { ls: Vec<Linear> }

/// What happened on finished streets: bets by each seat, and who bet last (-1 nobody).
#[derive(Clone, Copy, Debug)]
pub struct Past { pub bets: [u8; 2], pub last: i8 }

impl OppModel {
    pub fn load(b: &[u8]) -> Self {
        let (_, mut m) = load_tensors(b);
        OppModel { ls: (0..3).map(|i| take_linear(&mut m, &format!("l{i}"))).collect() }
    }

    /// Strategy at one node.
    #[allow(clippy::too_many_arguments)]
    pub fn at(&self, h: &Hands, t: &Tree, sp: &Spec, street: usize, opp: usize, past: &[Past], node: usize) -> (usize, Vec<f32>) { self.nodes(h, t, sp, street, opp, past, Some(node)).pop().unwrap() }

    /// Strategy at every node where `opp` acts: (node, [action][hand]).
    pub fn policies(&self, h: &Hands, t: &Tree, sp: &Spec, street: usize, opp: usize, past: &[Past]) -> Vec<(usize, Vec<f32>)> { self.nodes(h, t, sp, street, opp, past, None) }

    #[allow(clippy::too_many_arguments)]
    fn nodes(&self, h: &Hands, t: &Tree, sp: &Spec, street: usize, opp: usize, past: &[Past], only: Option<usize>) -> Vec<(usize, Vec<f32>)> {
        let mut f = vec![0f32; h.n * feat::F];
        feat::fast(h, &mut f);
        self.nodes_f(h, t, sp, street, opp, past, only, &self.first(h.n, &f))
    }
    /// First layer applied to the hand features alone.
    pub fn first(&self, n: usize, f: &[f32]) -> Vec<f32> {
        let w = feat::F + NP;
        let mut x = vec![0f32; n * w];
        for i in 0..n { x[i * w..i * w + feat::F].copy_from_slice(&f[i * feat::F..(i + 1) * feat::F]); }
        let mut a = vec![];
        self.ls[0].run(&x, n, &mut a);
        a
    }
    #[allow(clippy::too_many_arguments)]
    pub fn nodes_f(&self, h: &Hands, t: &Tree, sp: &Spec, street: usize, opp: usize, past: &[Past], only: Option<usize>, l1: &[f32]) -> Vec<(usize, Vec<f32>)> {
        let n = h.n;
        let w = feat::F + NP;
        let hw = l1.len() / n;
        let mut zero = vec![];
        self.ls[0].run(&vec![0f32; w], 1, &mut zero);
        let (mut a, mut b) = (vec![], vec![]);
        let mut out = vec![];
        for (id, nd) in t.nodes.iter().enumerate() {
            let Kind::Act { player, first, n: na, .. } = nd.kind else { continue };
            if player as usize != opp || only.is_some_and(|x| x != id) { continue; }
            // actions so far this street, from the root down
            let mut path = vec![];
            let mut k = id;
            while k != 0 { let p = t.nodes[k].parent as usize; if let Kind::Act { player, .. } = t.nodes[p].kind { path.push((player as usize, t.nodes[k].act)); } k = p; }
            let p = public(sp, nd, street, opp, past, &path);
            let mut px = vec![0f32; w];
            px[feat::F..].copy_from_slice(&p);
            let mut pb = vec![];
            self.ls[0].run(&px, 1, &mut pb);
            a.clear(); a.extend_from_slice(l1);
            for r in a.chunks_exact_mut(hw) { for ((v, &q), &z) in r.iter_mut().zip(&pb).zip(&zero) { *v += q - z; } }
            for v in &mut a { *v = v.max(0.0); }
            self.ls[1].run(&a, n, &mut b);
            for v in &mut b { *v = v.max(0.0); }
            self.ls[2].run(&b, n, &mut a);
            let top = nd.bets[0].max(nd.bets[1]);
            let call = top - nd.bets[opp];
            let pot = sp.pot + nd.bets[0] + nd.bets[1];
            let acts: Vec<Act> = (0..na as usize).map(|j| t.nodes[first as usize + j].act).collect();
            // which tree action stands for each model output
            let sizes: Vec<(usize, f32, bool)> = acts.iter().enumerate().filter_map(|(j, a)| if let Act::Bet(v) = a { Some((j, (*v - top) as f32 / (pot + call) as f32, *v >= sp.stack)) } else { None }).collect();
            // share of each model output given to each tree action: raises spread smoothly over nearby sizes
            let mut to = vec![vec![0f32; na as usize]; NA];
            for (o, row) in to.iter_mut().enumerate() {
                match o {
                    0 | 1 => { let k = if o == 0 { Act::Fold } else { Act::Call }; if let Some(j) = acts.iter().position(|a| *a == k) { row[j] = 1.0; } }
                    _ => {
                        for &(j, f, allin) in &sizes {
                            let d = if o == NA - 1 { if allin { 0.0 } else { 9.0 } } else { (f.max(0.05) / SIZES[o - 2]).ln() / 0.12 };
                            row[j] = (-0.5 * (d * d).min(160.0)).exp();
                        }
                        let z: f32 = row.iter().sum();
                        if z > 0.0 { for v in row.iter_mut() { *v /= z; } }
                    }
                }
            }
            let live: Vec<usize> = (0..NA).filter(|&o| to[o].iter().any(|&v| v > 0.0)).collect();
            let mut st = vec![0f32; na as usize * n];
            for i in 0..n {
                let z = &a[i * NA..(i + 1) * NA];
                let m = live.iter().map(|&o| z[o]).fold(f32::MIN, f32::max);
                let s: f32 = live.iter().map(|&o| (z[o] - m).exp()).sum();
                for &o in &live { let v = (z[o] - m).exp() / s; for j in 0..na as usize { st[j * n + i] += v * to[o][j]; } }
            }
            out.push((id, st));
        }
        out
    }
}

/// Must match `public` in train/oppmodel.py.
fn public(sp: &Spec, nd: &Node, s: usize, me: usize, past: &[Past], path: &[(usize, Act)]) -> [f32; NP] {
    let mut x = [0f32; NP];
    let top = nd.bets[0].max(nd.bets[1]);
    let (pot, call) = ((sp.pot + nd.bets[0] + nd.bets[1]) as f32, (top - nd.bets[me]) as f32);
    let is_bet = |a: &Act| matches!(a, Act::Bet(_));
    x[s] = 1.0;
    x[4] = me as f32;
    x[5] = (pot / 200.0).ln() / 5.0;
    x[6] = call / pot;
    x[7] = ((sp.stack - nd.bets[me]) as f32 / pot + 0.01).ln() / 5.0;
    x[8] = path.iter().filter(|p| is_bet(&p.1)).count().min(3) as f32 / 3.0;
    x[9] = path.is_empty() as u8 as f32;
    x[10] = (call / (pot - call).max(1.0)).min(3.0);
    for (q, p) in past.iter().enumerate() {
        x[11 + 3 * q] = p.bets[me].min(3) as f32 / 3.0;
        x[12 + 3 * q] = p.bets[1 - me].min(3) as f32 / 3.0;
        x[13 + 3 * q] = if p.last < 0 { 0.0 } else if p.last as usize == me { 1.0 } else { -1.0 };
    }
    x[20] = path.iter().filter(|p| p.0 == me && is_bet(&p.1)).count().min(3) as f32 / 3.0;
    // a check: a call with nothing to call
    let mut bets = sp.bets;
    let mut checked = false;
    for (p, a) in path.iter().rev() { match a { Act::Call => { if bets[1 - p] == bets[*p] && *p == me { checked = true; } bets[*p] = bets[1 - p]; } Act::Bet(v) => bets[*p] = *v, _ => {} } }
    x[21] = checked as u8 as f32;
    x
}
