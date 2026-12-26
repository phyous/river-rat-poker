//! Heads-up play by continual re-solving: at every decision, solve the current street with both
//! ranges, the exact sizes the opponent has used, and a value net standing in for later streets.
use crate::{cards::*, net::*, solver::*, terminal::*, tree::*};
use std::collections::HashMap;
use std::rc::Rc;

pub struct Nets { pub pre: PreNet, pub flop: Net, pub turn: Net, /// start-of-street nets [flop, turn, river], needed only for safe re-solving
    pub start: Option<[Net; 3]> }

#[derive(Clone)]
pub struct Cfg {
    pub sizes: [Vec<Vec<f32>>; 4], // per street, per raise depth
    pub iters: [usize; 4],
    pub max_raises: [usize; 4],
    /// drop actions the solver plays less often than this, then renormalise
    pub purify: f32,
    /// the same before the flop, where rare plays protect the common ones (3% made the opening strategy about six times easier to exploit)
    pub purify_pre: f32,
    /// consult the value net once every this many solver iterations
    pub every: usize,
    pub every_pre: usize,
    /// safe re-solving: 0 off; otherwise the share of the opponent's starting weight spread evenly over all hands (1 = classic gadget)
    pub safe: f32,
    /// bet sizes to expect from a human opponent, so their usual bets need no new solve
    pub guest: Option<Vec<f32>>,
    /// [preflop, later]: once the opponent bets, judge their range by "bet" rather than by the exact size (see Spec::narrow)
    pub narrow: [bool; 2],
    /// share of the opponent's range before a street's betting that survives it whatever they did, so no hand is ever ruled out for good
    pub broad: f32,
    /// how far to believe that the opponent plays like the solver: their range moves by its frequencies to this power (1 = fully)
    pub trust: f32,
}

impl Default for Cfg {
    fn default() -> Self {
        let post = vec![vec![0.33, 0.5, 0.75, 1.0, 1.5, 2.5], vec![0.5, 1.0], vec![0.75], vec![1.0]];
        Cfg {
            sizes: [vec![vec![0.5, 0.75, 1.0], vec![1.0, 1.5], vec![0.7, 1.1], vec![0.8]], post.clone(), post.clone(), vec![vec![0.25, 0.5, 0.75, 1.0, 1.5, 2.5], vec![0.4, 0.75, 1.25], vec![0.6, 1.0], vec![1.0]]],
            iters: [1000, 800, 800, 800],
            max_raises: [5, 3, 3, 4],
            purify: 0.03,
            purify_pre: 0.03,
            // asking less often looks accurate in value but leaves strategies far from converged (see turnexam)
            every: 1,
            every_pre: 1,
            safe: 0.0,
            guest: None,
            narrow: [false; 2],
            broad: 0.0,
            trust: 1.0,
        }
    }
}

impl Cfg {
    /// "key=value" overrides, for experiments: purify=0.05, iters=0.5 (scale), tree=small|wide
    pub fn set(&mut self, kv: &str) {
        let (k, v) = kv.split_once('=').expect("key=value");
        match k {
            "narrow" => self.narrow = match v { "0" => [false; 2], "pre" => [true, false], "post" => [false, true], _ => [true; 2] },
            "broad" => self.broad = v.parse().unwrap(),
            "trust" => self.trust = v.parse().unwrap(),
            "preiters" => self.iters[0] = v.parse().unwrap(),
            "safe" => self.safe = v.parse().unwrap(),
            "every" => self.every = v.parse().unwrap(),
            "purify" => self.purify = v.parse().unwrap(),
            "prepurify" => self.purify_pre = v.parse().unwrap(),
            "iters" => { let f: f32 = v.parse().unwrap(); for i in &mut self.iters { *i = (*i as f32 * f) as usize; } }
            "tree" => match v {
                "small" => { let p = vec![vec![0.33, 0.75, 1.5], vec![0.75], vec![1.0]]; for s in 1..4 { self.sizes[s] = p.clone(); } self.max_raises = [5, 3, 3, 3]; }
                "deepstack" => { let p = vec![vec![0.5, 1.0, 2.0], vec![0.5, 1.0, 2.0], vec![1.0]]; for s in 1..4 { self.sizes[s] = p.clone(); } }
                _ => panic!("tree {v}"),
            },
            _ => panic!("unknown setting {k}"),
        }
    }
}

/// A finished solve of one street, kept so in-tree replies need no new solve.
struct Solved { tree: Tree, n: usize, strat: Vec<Vec<f32>>, cfv: [Vec<f32>; 2], /// opponent's root range if safe re-solving chose it
    root: Option<(usize, Vec<f32>)> }

impl Solved {
    fn s(&self, node: usize, a: usize) -> &[f32] { &self.strat[node][a * self.n..(a + 1) * self.n] }
}

/// What a decision looked like, for variance-reduced scoring and for the UI.
#[derive(Clone, Debug)]
pub struct Decision {
    pub street: usize,
    pub acts: Vec<Act>,
    pub chosen: usize,
    /// probabilities for the hand actually held
    pub probs: Vec<f32>,
    /// value in chips of each action for the hand held
    pub evs: Vec<f32>,
    /// my range (1326) before acting, and P(action | hand) as really played
    pub range: Vec<f32>,
    pub policy: Vec<Vec<f32>>,
    /// opponent's value in chips for each of their hands after each action (1326 each)
    pub opp_q: Vec<Vec<f32>>,
}

pub struct StreetCtx { pub h: Hands, pub eq: Vec<f32>, pub sd: Option<Showdown> }

#[derive(Clone)]
pub struct Hand<'a> {
    /// Apply the frozen Population forecast once, before the flop is exposed.
    #[cfg(feature = "population")]
    pub population: bool,
    nets: &'a Nets,
    pub cfg: &'a Cfg,
    pub me: usize, // 0 = big blind, 1 = button
    pub hole: (u8, u8),
    pub board: Vec<u8>,
    pub street: usize,
    pub pot: i32,
    pub stack: i32,
    pub stack0: i32,
    pub blinds: (i32, i32),
    /// both players' ranges at the start of the street, [bb, button], over all 1326 combos
    pub range: [Vec<f32>; 2],
    pub hist: Vec<Act>,
    pub ctx: Rc<StreetCtx>,
    /// earlier streets, kept for scoring
    pub past: Vec<Rc<StreetCtx>>,
    solved: Option<Rc<Solved>>,
    /// my own strategies as really played this street: (history length, [action][hand] local, action list)
    mine: Vec<(usize, Vec<Act>, Vec<f32>)>,
    pub decisions: Vec<Decision>,
    pub log_ranges: Vec<[Vec<f32>; 2]>,
    pub log_pots: Vec<i32>,
    /// a model of this opponent and how far to trust it
    pub model: Option<(&'a crate::opp::OppModel, f32)>,
    pub past_bets: Vec<crate::opp::Past>,
    forced: Option<Act>,
}

/// Preflop all-in matrix and solves are the same every hand; share them.
pub struct Shared { pub eq_pre: Vec<f32>, cache: std::sync::Mutex<HashMap<String, std::sync::Arc<CachedPre>>>, root: std::sync::OnceLock<[Vec<f32>; 2]> }
struct CachedPre { strat: Vec<Vec<f32>>, cfv: [Vec<f32>; 2] }
impl Shared {
    pub fn new(n: &Nets) -> Self { Shared { eq_pre: n.pre.equity_1326(), cache: Default::default(), root: Default::default() } }
    /// Expected chips for every starting hand of [bb, button] when both sides play the solution.
    pub fn root_ev(&self, h: &Hand) -> &[Vec<f32>; 2] {
        self.root.get_or_init(|| {
            let mut g = Hand::new(h.nets, h.cfg, 1, (0, 1), h.stack0, h.blinds.0, h.blinds.1);
            g.ensure_solved(self);
            let sv = g.solved.clone().unwrap();
            [0, 1].map(|p| { let m = g.mass_against(&sv, 0, 1 - p); (0..1326).map(|i| sv.cfv[p][i] * h.blinds.1 as f32 / m[i]).collect() })
        })
    }
}

fn pre_ctx() -> StreetCtx { StreetCtx { h: Hands::new(&[]), eq: vec![], sd: None } }

impl<'a> Hand<'a> {
    pub fn new(nets: &'a Nets, cfg: &'a Cfg, me: usize, hole: (u8, u8), stack: i32, sb: i32, bb: i32) -> Self {
        Hand {
            #[cfg(feature = "population")]
            population: false,
            nets, cfg, me, hole, board: vec![], street: 0, pot: 0, stack, stack0: stack, blinds: (sb, bb),
            range: [vec![1.0 / 1326.0; 1326], vec![1.0 / 1326.0; 1326]],
            hist: vec![], ctx: Rc::new(pre_ctx()), solved: None, mine: vec![], decisions: vec![], log_ranges: vec![], log_pots: vec![], past: vec![], model: None, past_bets: vec![], forced: None,
        }
    }

    /// Join a hand after the flop, once only two players are left. `me`: 0 acts first. Folded players' chips are in the pot.
    pub fn postflop(nets: &'a Nets, cfg: &'a Cfg, me: usize, board: &[u8], ranges: [Vec<f32>; 2], pot: i32, stack: i32, bb: i32) -> Self {
        let mut h = Hand::new(nets, cfg, me, (0, 1), stack, bb / 2, bb);
        h.pot = pot;
        h.board = board.to_vec();
        h.street = board.len() - 2;
        h.range = ranges;
        for r in &mut h.range { crate::ranges::normalise(r); }
        h.ctx = Rc::new(Self::context(board));
        h
    }

    pub fn context(board: &[u8]) -> StreetCtx {
        let h = Hands::new(board);
        let sd = if board.len() == 5 { Some(Showdown::new(&h)) } else { None };
        let eq = if board.len() < 5 { equity_matrix(&h) } else { vec![] };
        StreetCtx { h, eq, sd }
    }

    fn spec(&self) -> Spec {
        let st = self.street;
        Spec {
            pot: self.pot, stack: self.stack, bets: if st == 0 { [self.blinds.1, self.blinds.0] } else { [0, 0] },
            first: if st == 0 { 1 } else { 0 }, min_bet: self.blinds.1, river: st == 3,
            sizes: self.cfg.sizes[st].clone(), allin: true, history: self.hist.clone(), max_raises: self.cfg.max_raises[st], guest: if st > 0 { self.cfg.guest.clone().map(|v| (1 - self.me as u8, v)) } else { None }, mid: None, narrow: if self.cfg.narrow[(st > 0) as usize] { Some(1 - self.me as u8) } else { None }, shallow: f32::MAX,
        }
    }

    fn walk(t: &Tree, hist: &[Act]) -> Option<Vec<usize>> {
        let mut v = vec![0];
        for a in hist { v.push(t.child(*v.last().unwrap(), *a)?); }
        Some(v)
    }

    fn ensure_solved(&mut self, sh: &Shared) {
        if let Some(s) = &self.solved { if let Some(p) = Self::walk(&s.tree, &self.hist) {
            // with `narrow`, a new bet by the opponent needs a new solve unless it was their only size
            let sizes = |i: usize| if let Kind::Act { player, first, n, .. } = s.tree.nodes[i].kind { if player as usize == self.me { 1 } else { s.tree.nodes[first as usize..first as usize + n as usize].iter().filter(|x| matches!(x.act, Act::Bet(_))).count() } } else { 1 };
            if !self.cfg.narrow[(self.street > 0) as usize] || p.iter().zip(&self.hist).all(|(&i, a)| !matches!(a, Act::Bet(_)) || sizes(i) == 1) { return; }
        } }
        let sp = self.spec();
        let tree = Tree::build(&sp);
        let key = format!("{} {:?} {:?} {}", self.stack, self.blinds, self.hist, if self.model.is_some() { self.me } else { 9 });
        // a preflop re-solve depends only on the line and what I already played, which is itself a function of the line
        if self.street == 0 {
            if let Some(c) = sh.cache.lock().unwrap().get(&key) {
                self.solved = Some(Rc::new(Solved { tree, n: 1326, strat: c.strat.clone(), cfv: c.cfv.clone(), root: None }));
                return;
            }
            // class space: 169 hands instead of 1,326
            let pre = &self.nets.pre;
            let (h, net) = (PreNet::hands169(), NetCtx::Preflop(pre));
            let r = [0, 1].map(|p| pre.to_classes(&self.range[p]));
            let mut s = Solver::new(&tree, pre.board(&h, &net), sp.stack, &r[0], &r[1]);
            let path = Self::walk(&tree, &self.hist).expect("history is in the tree");
            for (at, acts, pol) in &self.mine {
                let node = path[*at];
                if let Kind::Act { first, n: na, .. } = tree.nodes[node].kind {
                    let mut st = vec![0f32; na as usize * 169];
                    for a in 0..na as usize { if let Some(j) = acts.iter().position(|x| *x == tree.nodes[first as usize + a].act) { for (i, &c) in pre.cls.iter().enumerate() { st[a * 169 + c as usize] = pol[j * 1326 + i]; } } }
                    s.frozen.push((node, st));
                }
            }
            if let Some((m, trust)) = self.model {
                let size = pre.to_classes(&vec![1.0; 1326]);
                s.trust = trust;
                s.model = m.policies(&self.ctx.h, &tree, &sp, 0, 1 - self.me, &[]).into_iter().map(|(i, st)| (i, st.chunks_exact(1326).flat_map(|v| pre.to_classes(v).iter().zip(&size).map(|(a, b)| a / b).collect::<Vec<_>>()).collect())).collect();
            }
            s.every = self.cfg.every_pre;
            s.run(Opts::n(self.cfg.iters[0]));
            s.eval_average();
            let strat = (0..tree.nodes.len()).map(|i| if let Kind::Act { .. } = tree.nodes[i].kind { s.strat_node(i).chunks_exact(169).flat_map(|v| pre.spread(v)).collect() } else { vec![] }).collect::<Vec<Vec<f32>>>();
            let cfv = [0, 1].map(|p: usize| s.cfv[p].chunks_exact(169).flat_map(|v| pre.spread(v)).collect::<Vec<f32>>());
            drop(s);
            sh.cache.lock().unwrap().insert(key, std::sync::Arc::new(CachedPre { strat: strat.clone(), cfv: cfv.clone() }));
            self.solved = Some(Rc::new(Solved { tree, n: 1326, strat, cfv, root: None }));
            return;
        }
        let h = &self.ctx.h;
        let n = h.n;
        let loc = |r: &[f32]| -> Vec<f32> { let mut v: Vec<f32> = h.idx.iter().map(|&i| r[i as usize]).collect(); crate::ranges::normalise(&mut v); v };
        let (r0, r1) = (loc(&self.range[0]), loc(&self.range[1]));
        let net = match self.street { 1 => Some(NetCtx::Board(self.nets.flop.bind(h))), 2 => Some(NetCtx::Board(self.nets.turn.bind(h))), _ => None };
        let eq: Option<&[f32]> = match self.street { 3 => None, _ => Some(&self.ctx.eq) };
        let mut s = Solver::new(&tree, Board { h, sd: self.ctx.sd.as_ref(), eq, mass: None, net: net.as_ref() }, sp.stack, &r0, &r1);
        let path = Self::walk(&tree, &self.hist).expect("history is in the tree");
        for (at, acts, pol) in &self.mine {
            // carry my played strategy over to the new tree: match actions, unmatched ones get zero
            let node = path[*at];
            if let Kind::Act { first, n: na, .. } = tree.nodes[node].kind {
                let mut st = vec![0f32; na as usize * n];
                for a in 0..na as usize {
                    if let Some(j) = acts.iter().position(|x| *x == tree.nodes[first as usize + a].act) { st[a * n..(a + 1) * n].copy_from_slice(&pol[j * n..(j + 1) * n]); }
                }
                s.frozen.push((node, st));
            }
        }
        if let Some((m, trust)) = self.model { s.trust = trust; s.model = m.policies(h, &tree, &sp, self.street, 1 - self.me, &self.past_bets); }
        if let (true, Some(start)) = (self.cfg.safe > 0.0, &self.nets.start) {
            let opp = 1 - self.me;
            // what each opposing hand is worth on this board if both sides play well, against my real range
            let k = 16;
            let (mut r, mut v) = (vec![0f32; n * k], vec![0f32; n * k]);
            for i in 0..n { r[i * k] = r1[i]; r[i * k + 1] = r0[i]; }
            let river_eq;
            let e: &[f32] = if self.street == 3 { river_eq = equity_matrix(h); &river_eq } else { &self.ctx.eq };
            NetCtx::Board(start[self.street - 1].bind(h)).eval(h, e, &r, &mut v, k, &[1.0], &[sp.stack as f32 / sp.pot as f32], 0, &mut Default::default());
            let theirs = if opp == 0 { &r0 } else { &r1 };
            let base: Vec<f32> = theirs.iter().map(|x| self.cfg.safe / n as f32 + (1.0 - self.cfg.safe) * x).collect();
            s.gadget = Some(Gadget::new(opp, (0..n).map(|i| v[i * k + opp]).collect(), base));
        }
        s.every = self.cfg.every;
        s.run(Opts::n(self.cfg.iters[self.street]));
        s.eval_average();
        let strat = (0..tree.nodes.len()).map(|i| if let Kind::Act { .. } = tree.nodes[i].kind { s.strat_node(i).to_vec() } else { vec![] }).collect::<Vec<_>>();
        let cfv = s.cfv.clone();
        let root = s.gadget.as_ref().map(|g| (g.opp, s.reach_at(g.opp, 0).to_vec()));
        drop(s);
        self.solved = Some(Rc::new(Solved { tree, n, strat, cfv, root }));
    }

    /// Ranges after `hist` this street, local indices: mine by what I played, theirs by the solve.
    fn ranges_now(&self, sv: &Solved) -> [Vec<f32>; 2] {
        let h = &self.ctx.h;
        let n = h.n;
        let mut r = [0, 1].map(|p| h.idx.iter().map(|&i| self.range[p][i as usize]).collect::<Vec<f32>>());
        if let Some((p, x)) = &sv.root { r[*p] = x.clone(); }
        let path = Self::walk(&sv.tree, &self.hist).unwrap();
        for (k, w) in path.windows(2).enumerate() {
            if let Kind::Act { player, first, .. } = sv.tree.nodes[w[0]].kind {
                let a = w[1] - first as usize;
                let p = player as usize;
                if let Some((_, acts, pol)) = self.mine.iter().find(|m| m.0 == k) {
                    let j = acts.iter().position(|x| *x == self.hist[k]).unwrap();
                    for x in 0..n { r[p][x] *= pol[j * n + x]; }
                } else { for (x, s) in r[p].iter_mut().zip(sv.s(w[0], a)) { *x *= s; } }
            }
        }
        for v in &mut r {
            let s: f32 = v.iter().sum();
            // the solver says this line never happens: keep playing against a broad range
            if s < 1e-9 { v.fill(1.0); }
            crate::ranges::normalise(v);
        }
        r
    }

    /// My strategy at this point for every hand I could hold: (actions, [action][hand] local).
    pub fn policy(&mut self, sh: &Shared) -> (Vec<Act>, Vec<f32>) {
        self.ensure_solved(sh);
        let sv = self.solved.clone().unwrap();
        let n = sv.n;
        let node = *Self::walk(&sv.tree, &self.hist).unwrap().last().unwrap();
        let (first, na) = if let Kind::Act { first, n, player, .. } = sv.tree.nodes[node].kind { assert_eq!(player as usize, self.me); (first as usize, n as usize) } else { panic!("not my turn") };
        let acts: Vec<Act> = (0..na).map(|a| sv.tree.nodes[first + a].act).collect();
        let mut pol = sv.strat[node].clone();
        let cut = if self.street == 0 { self.cfg.purify_pre } else { self.cfg.purify };
        for x in 0..n {
            let mut s = 0.0;
            for a in 0..na { let v = &mut pol[a * n + x]; if *v < cut { *v = 0.0; } s += *v; }
            for a in 0..na { pol[a * n + x] /= s; }
        }
        (acts, pol)
    }

    /// Solve the current street now, before anyone has asked for a decision.
    pub fn ponder(&mut self, sh: &Shared) { if self.stack > 0 && !self.all_in_called() { self.ensure_solved(sh); } }

    /// Replay a decision that was already made (for re-scoring logged hands).
    pub fn replay(&mut self, sh: &Shared, a: Act) -> bool {
        let (acts, _) = self.policy(sh);
        if !acts.contains(&a) { return false; }
        self.forced = Some(a);
        self.act(sh, &mut Rng::new(0));
        true
    }

    /// Decide. The history must end with the opponent's action (or be empty when I open).
    pub fn act(&mut self, sh: &Shared, rng: &mut Rng) -> Act {
        let (acts, pol) = self.policy(sh);
        let sv = self.solved.clone().unwrap();
        let (n, na) = (sv.n, acts.len());
        let node = *Self::walk(&sv.tree, &self.hist).unwrap().last().unwrap();
        let first = if let Kind::Act { first, .. } = sv.tree.nodes[node].kind { first as usize } else { unreachable!() };
        let me = self.ctx.h.c.iter().position(|&c| combo_index(c.0, c.1) == combo_index(self.hole.0, self.hole.1)).unwrap();
        let probs: Vec<f32> = (0..na).map(|a| pol[a * n + me]).collect();
        let mut u = rng.f();
        let mut ch = na - 1;
        for a in 0..na { if u < probs[a] { ch = a; break; } u -= probs[a]; }
        if let Some(a) = self.forced.take() { ch = acts.iter().position(|x| *x == a).unwrap(); } else { while probs[ch] == 0.0 { ch -= 1; } }
        let r = self.ranges_now(&sv);
        let scale = if sv.tree.pot > 0.0 { sv.tree.pot } else { self.blinds.1 as f32 };
        let full = |v: &dyn Fn(usize) -> f32| { let mut o = vec![0f32; 1326]; for (i, &j) in self.ctx.h.idx.iter().enumerate() { o[j as usize] = v(i); } o };
        // values per hand: solver cfvs divided by the opposing reach they were computed with
        let evs = {
            let opp = self.mass_against(&sv, node, 1 - self.me);
            (0..na).map(|a| sv.cfv[self.me][(first + a) * n + me] * scale / opp[me].max(1e-9)).collect()
        };
        let opp_q = (0..na).map(|a| {
            let m = self.mass_against(&sv, first + a, self.me);
            full(&|i| if m[i] > 1e-7 { sv.cfv[1 - self.me][(first + a) * n + i] * scale / m[i] } else { 0.0 })
        }).collect();
        self.decisions.push(Decision {
            street: self.street, acts: acts.clone(), chosen: ch, probs, evs,
            range: full(&|i| r[self.me][i]), policy: (0..na).map(|a| full(&|i| pol[a * n + i])).collect(), opp_q,
        });
        self.mine.push((self.hist.len(), acts.clone(), pol));
        self.hist.push(acts[ch]);
        acts[ch]
    }

    /// Compatible reach mass of player `p` at `node` (as the solve saw it) against each hand.
    fn mass_against(&self, sv: &Solved, node: usize, p: usize) -> Vec<f32> {
        let h = &self.ctx.h;
        let n = h.n;
        let mut r: Vec<f32> = match &sv.root { Some((q, x)) if *q == p => x.clone(), _ => { let mut r: Vec<f32> = h.idx.iter().map(|&i| self.range[p][i as usize]).collect(); crate::ranges::normalise(&mut r); r } };
        let mut path = vec![node];
        while *path.last().unwrap() != 0 { path.push(sv.tree.nodes[*path.last().unwrap()].parent as usize); }
        for w in path.windows(2) {
            if let Kind::Act { player, first, .. } = sv.tree.nodes[w[1]].kind {
                if player as usize == p { for (x, s) in r.iter_mut().zip(sv.s(w[1], w[0] - first as usize)) { *x *= s; } }
            }
        }
        let (mut i, mut o) = (vec![0f32; n * 16], vec![0f32; n * 16]);
        for x in 0..n { i[x * 16] = r[x]; }
        compat(h, &i, &mut o, 16);
        (0..n).map(|x| o[x * 16]).collect()
    }

    pub fn opponent(&mut self, a: Act) { self.hist.push(a); }

    /// What the opponent's last action cost it with the hand it really held, in chips: the solver's value of that spot for the hand
    /// minus the value of the action taken. Zero on average for a balanced opponent.
    pub fn opponent_loss(&mut self, sh: &Shared, held: (u8, u8)) -> Option<f64> {
        self.ensure_solved(sh);
        let sv = self.solved.clone()?;
        let path = Self::walk(&sv.tree, &self.hist)?;
        let (child, node) = (path[path.len() - 1], path[path.len() - 2]);
        let opp = 1 - self.me;
        let j = self.ctx.h.c.iter().position(|&c| combo_index(c.0, c.1) == combo_index(held.0, held.1))?;
        let m = self.mass_against(&sv, node, self.me)[j];
        if m < 1e-7 { return None; }
        let scale = if sv.tree.pot > 0.0 { sv.tree.pot } else { self.blinds.1 as f32 };
        Some(((sv.cfv[opp][node * sv.n + j] - sv.cfv[opp][child * sv.n + j]) * scale / m) as f64)
    }

    /// Street is over: update both ranges, then deal `cards`.
    pub fn next_street(&mut self, sh: &Shared, cards: &[u8]) {
        self.ensure_solved(sh);
        let sv = self.solved.clone().unwrap();
        let mut r = self.ranges_now(&sv);
        if self.cfg.broad > 0.0 || self.cfg.trust < 1.0 {
            let (p, b) = (1 - self.me, self.cfg.broad);
            let mut old: Vec<f32> = self.ctx.h.idx.iter().map(|&i| self.range[p][i as usize]).collect();
            crate::ranges::normalise(&mut old);
            if self.cfg.trust < 1.0 { for (x, o) in r[p].iter_mut().zip(&old) { if *o > 0.0 { *x = o * (*x / o).max(0.0).powf(self.cfg.trust); } } crate::ranges::normalise(&mut r[p]); }
            for (x, o) in r[p].iter_mut().zip(old) { *x = (1.0 - b) * *x + b * o; }
        }
        let end = *Self::walk(&sv.tree, &self.hist).unwrap().last().unwrap();
        let bet = sv.tree.nodes[end].bets[0].max(sv.tree.nodes[end].bets[1]);
        self.pot += 2 * bet;
        self.stack -= bet;
        #[cfg(feature = "population")]
        if self.population && self.street == 0 && self.stack > 0 {
            crate::population::adjust(&mut r[1 - self.me], &self.nets.pre.cls, self.me, &self.hist);
        }
        for p in 0..2 {
            let mut f = vec![0f32; 1326];
            for (i, &j) in self.ctx.h.idx.iter().enumerate() { f[j as usize] = r[p][i]; }
            self.range[p] = f;
        }
        self.log_ranges.push(self.range.clone());
        self.log_pots.push(self.pot);
        let mut pb = crate::opp::Past { bets: [0, 0], last: -1 };
        for (k, a) in self.hist.iter().enumerate() { let p = if self.street == 0 { 1 - k % 2 } else { k % 2 }; if let Act::Bet(_) = a { pb.bets[p] += 1; pb.last = p as i8; } }
        self.past_bets.push(pb);
        self.board.extend(cards);
        self.street = match self.board.len() { 3 => 1, 4 => 2, 5 => 3, _ => panic!() };
        for p in 0..2 {
            for (i, &(a, b)) in combos().iter().enumerate() { if self.board.contains(&a) || self.board.contains(&b) { self.range[p][i] = 0.0; } }
            crate::ranges::normalise(&mut self.range[p]);
        }
        let h = Hands::new(&self.board);
        let sd = if self.street == 3 { Some(Showdown::new(&h)) } else { None };
        let eq = if self.street < 3 && self.stack > 0 { equity_matrix(&h) } else { vec![] };
        self.past.push(std::mem::replace(&mut self.ctx, Rc::new(StreetCtx { h, eq, sd })));
        self.hist.clear();
        self.mine.clear();
        self.solved = None;
    }

    /// Both ranges after this street's actions, over 1326 combos.
    pub fn ranges_full(&mut self, sh: &Shared) -> [Vec<f32>; 2] {
        self.ensure_solved(sh);
        let sv = self.solved.clone().unwrap();
        self.ranges_now(&sv).map(|r| { let mut f = vec![0f32; 1326]; for (i, &j) in self.ctx.h.idx.iter().enumerate() { f[j as usize] = r[i]; } f })
    }

    /// My range right now over 1326 combos, as really played (for scoring at the end of a hand).
    pub fn my_range_now(&mut self, sh: &Shared) -> Vec<f32> {
        if self.hist.is_empty() { return self.range[self.me].clone(); }
        self.ensure_solved(sh);
        let sv = self.solved.clone().unwrap();
        let r = self.ranges_now(&sv);
        let mut f = vec![0f32; 1326];
        for (i, &j) in self.ctx.h.idx.iter().enumerate() { f[j as usize] = r[self.me][i]; }
        f
    }
}
