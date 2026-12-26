//! The turn solved together with every river, to the end of the hand: each turn iteration is followed by one iteration of all the river
//! games it can lead to (street ends x 48 cards). No value net is involved. Costs 10 to 90 core-seconds, against well under one with a net.
use crate::{cards::*, solver::*, terminal::*, tree::*};
use rayon::prelude::*;
use std::sync::{atomic::*, Mutex};

pub struct RiverCard { h: Hands, sd: Showdown, map: Vec<usize> }
pub fn river_cards(h: &Hands) -> Vec<RiverCard> {
    (0..52u8).filter(|c| !h.board.contains(c)).map(|c| {
        let mut b = h.board.clone();
        b.push(c);
        let h5 = Hands::new(&b);
        let sd = Showdown::new(&h5);
        let map = h5.idx.iter().map(|j| h.idx.binary_search(j).unwrap()).collect();
        RiverCard { h: h5, sd, map }
    }).collect()
}

/// One river tree per street end of the turn tree `t`, in the order the solver asks about them, with the chips behind.
pub fn river_trees(t: &Tree, sp: &Spec, sizes: &[Vec<f32>], max_raises: usize) -> Vec<(Tree, i32)> {
    t.nodes.iter().filter_map(|nd| if let Kind::Leaf { pot } = nd.kind {
        let stack = sp.stack - nd.bets[0];
        let r = Spec { pot: pot as i32, stack, bets: [0, 0], first: 0, river: true, sizes: sizes.to_vec(), history: vec![], max_raises, guest: None, mid: None, narrow: None, ..sp.clone() };
        Some((Tree::build(&r), stack))
    } else { None }).collect()
}

pub struct Joint<'a> { cards: &'a [RiverCard], sol: Vec<Mutex<Solver<'a>>>, average: AtomicBool, o: Opts }
impl<'a> Joint<'a> {
    pub fn new(cards: &'a [RiverCard], trees: &'a [(Tree, i32)], o: Opts) -> Self {
        let sol = trees.par_iter().flat_map_iter(|(t, stack)| cards.iter().map(move |c| {
            let z = vec![0f32; c.h.n];
            let mut s = Solver::new(t, Board { h: &c.h, sd: Some(&c.sd), eq: None, mass: None, net: None }, *stack, &z, &z);
            s.horizon = o.iters;
            Mutex::new(s)
        })).collect();
        Joint { cards, sol, average: AtomicBool::new(false), o }
    }
    /// From now on answer with the rivers' average strategies instead of taking another step.
    pub fn finish(&self) { self.average.store(true, Ordering::Relaxed); }

}
impl crate::net::StreetEnds for Joint<'_> {
    fn eval(&self, n: usize, r: &[f32], out: &mut [f32], k: usize, nl: usize) {
        let (nc, avg) = (self.cards.len(), self.average.load(Ordering::Relaxed));
        let res: Vec<[Vec<f32>; 2]> = (0..nl * nc).into_par_iter().map(|j| {
            let (l, c) = (j / nc, &self.cards[j % nc]);
            // column 2l+p is what player p faces, so it holds the other player's range
            let [r0, r1] = [1, 0].map(|q| c.map.iter().map(|&i| r[i * k + 2 * l + q]).collect::<Vec<f32>>());
            let mut s = self.sol[j].lock().unwrap();
            s.set_ranges(&r0, &r1);
            if avg { s.eval_average(); } else { s.run(Opts { iters: 1, ..self.o }); }
            [0, 1].map(|p| s.cfv_at(p, 0).to_vec())
        }).collect();
        out[..n * k].fill(0.0);
        for (j, v) in res.iter().enumerate() {
            let (l, c) = (j / nc, &self.cards[j % nc]);
            for p in 0..2 { for (x, &i) in v[p].iter().zip(&c.map) { out[i * k + 2 * l + p] += x / 44.0; } }
        }
    }
}
