//! Betting tree for ONE street. Player 0 is out of position postflop (the big blind),
//! player 1 is the button (small blind) and acts first preflop.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act { Fold, Call, Bet(i32) } // Call also means check; Bet(total chips this street)

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Act { player: u8, first: u32, n: u8, slot: u32 },
    /// `loser` folded; each side has `amt` chips at stake
    Fold { loser: u8, amt: f32 },
    /// both all in, or river showdown
    Show { amt: f32 },
    /// street over, more cards and betting to come: pot after the street
    Leaf { pot: f32 },
}

#[derive(Clone, Debug)]
pub struct Node {
    pub kind: Kind,
    pub act: Act,
    pub parent: u32,
    pub bets: [i32; 2],
}

#[derive(Clone)]
pub struct Spec {
    pub pot: i32,        // chips in the middle at the start of the street
    pub stack: i32,      // chips behind for each player at the start of the street
    pub bets: [i32; 2],  // blinds already posted (preflop), else 0
    pub first: u8,
    pub min_bet: i32,
    pub river: bool,
    /// pot fractions offered at raise depth 0, 1, 2, ... (last entry repeats)
    pub sizes: Vec<Vec<f32>>,
    /// offer all-in at every depth
    pub allin: bool,
    /// actions really taken so far this street; exact sizes are inserted in the tree
    pub history: Vec<Act>,
    pub max_raises: usize,
    /// extra pot fractions for one player's first bet of the street (sizes a person is likely to pick)
    pub guest: Option<(u8, Vec<f32>)>,
    /// Some(size of the last raise): start in the middle of a betting round, so a call can end it
    pub mid: Option<i32>,
    /// where this player really bet, offer them only that size: every hand that wants to bet then counts, not just those the
    /// solver happened to give this exact size among several of nearly equal value
    pub narrow: Option<u8>,
    /// before the river, offer all-in as a first bet only when less than this many pots remain behind. Deep all-ins hardly change
    /// hand values (0.001 pots) but make solves converge about twice as slowly
    pub shallow: f32,
}

pub struct Tree {
    pub nodes: Vec<Node>,
    pub slots: usize, // total action slots
    pub pot: f32,
}

struct St { player: u8, bets: [i32; 2], last_raise: i32, depth: usize, acted: bool, hist: Option<usize> }

impl Tree {
    pub fn build(s: &Spec) -> Tree {
        let mut t = Tree { nodes: vec![], slots: 0, pot: s.pot as f32 };
        t.nodes.push(Node { kind: Kind::Show { amt: 0.0 }, act: Act::Call, parent: 0, bets: s.bets });
        let mut q = std::collections::VecDeque::new();
        let blind = (s.bets[0] - s.bets[1]).abs().max(s.min_bet).max(s.bets[0].max(s.bets[1]));
        q.push_back((0usize, St { player: s.first, bets: s.bets, last_raise: s.mid.unwrap_or(blind), depth: 0, acted: s.mid.is_some(), hist: Some(0) }));
        while let Some((id, st)) = q.pop_front() {
            let acts = Self::actions(s, &st);
            let first = t.nodes.len() as u32;
            t.nodes[id].kind = Kind::Act { player: st.player, first, n: acts.len() as u8, slot: t.slots as u32 };
            t.slots += acts.len();
            let me = st.player as usize;
            for a in acts {
                let mut bets = st.bets;
                let half = s.pot as f32 / 2.0;
                let cid = t.nodes.len();
                let hist = match st.hist {
                    Some(k) if k < s.history.len() && s.history[k] == a => Some(k + 1),
                    _ => None,
                };
                let mut next = None;
                let kind = match a {
                    Act::Fold => Kind::Fold { loser: me as u8, amt: half + bets[me] as f32 },
                    Act::Call => {
                        let to_call = bets[1 - me] > bets[me];
                        bets[me] = bets[1 - me];
                        let closes = if to_call { st.acted || s.bets == [0, 0] || st.depth > 0 } else { st.acted };
                        if closes {
                            if bets[0] >= s.stack || s.river { Kind::Show { amt: half + bets[0] as f32 } }
                            else { Kind::Leaf { pot: (s.pot + 2 * bets[0]) as f32 } }
                        } else {
                            next = Some(St { player: 1 - st.player, bets, last_raise: st.last_raise, depth: st.depth, acted: true, hist });
                            Kind::Show { amt: 0.0 }
                        }
                    }
                    Act::Bet(x) => {
                        let lr = (x - bets[1 - me]).max(st.last_raise);
                        bets[me] = x;
                        next = Some(St { player: 1 - st.player, bets, last_raise: lr, depth: st.depth + 1, acted: true, hist });
                        Kind::Show { amt: 0.0 }
                    }
                };
                t.nodes.push(Node { kind, act: a, parent: id as u32, bets });
                if let Some(n) = next { q.push_back((cid, n)); }
            }
        }
        t
    }

    fn actions(s: &Spec, st: &St) -> Vec<Act> {
        let me = st.player as usize;
        let (mine, opp) = (st.bets[me], st.bets[1 - me]);
        let mut v = vec![];
        if opp > mine { v.push(Act::Fold); }
        v.push(Act::Call);
        let forced = match st.hist { Some(k) if k < s.history.len() => Some(s.history[k]), _ => None };
        if opp < s.stack {
            let mut b: Vec<i32> = vec![];
            let pot = s.pot + 2 * opp; // pot after a call
            let min = opp + st.last_raise.max(s.min_bet);
            if st.depth < s.max_raises || matches!(forced, Some(Act::Bet(_))) {
                let extra: &[f32] = match &s.guest { Some((p, v)) if *p == st.player && st.depth == 0 => v, _ => &[] };
                for &f in s.sizes[st.depth.min(s.sizes.len() - 1)].iter().chain(extra) {
                    let x = opp + (f * pot as f32).round() as i32;
                    let x = x.max(min);
                    if (x as f32) < 0.8 * s.stack as f32 { b.push(x); }
                }
            }
            let near = s.river || st.depth > 0 || ((s.stack - opp) as f32) < s.shallow * pot.max(1) as f32;
            if (s.allin && near) || b.is_empty() { b.push(s.stack); }
            if let Some(Act::Bet(x)) = forced {
                // replace near-duplicate sizes with the size really bet
                if !b.contains(&x) {
                    b.retain(|&y| y == s.stack || (y - x).abs() as f32 > 0.12 * (x - opp).max(1) as f32);
                    b.push(x);
                }
            }
            if let (Some(Act::Bet(x)), true) = (forced, s.narrow == Some(st.player)) { b = vec![x]; }
            b.sort();
            b.dedup();
            v.extend(b.into_iter().map(Act::Bet));
        }
        v
    }

    pub fn child(&self, id: usize, a: Act) -> Option<usize> {
        if let Kind::Act { first, n, .. } = self.nodes[id].kind {
            for c in first as usize..first as usize + n as usize {
                if self.nodes[c].act == a { return Some(c); }
            }
        }
        None
    }
}
