//! Coarse to fine. A river board has 1,081 hands but only about 84 different strengths. Solve the small game with one entry per strength
//! first (blockers averaged in), then start the full game from its regrets, so the full game only has to add the fine detail.
use crate::{cards::*, solver::*, terminal::*, tree::*};

pub struct Classes { pub n: usize, pub of: Vec<u16>, eq: Vec<f32>, mass: Vec<f32>, r: [Vec<f32>; 2], h: Hands }

/// Group equal-strength hands; `cut` splits each group further by how much each player likes the hand (1 = no split).
pub fn classes(h: &Hands, sd: &Showdown, r: [&[f32]; 2], cut: usize) -> Classes {
    let n = h.n;
    let mut of = vec![0u16; n];
    let (mut m, mut a) = (0usize, 0usize);
    for &e in &sd.groups {
        let g = &sd.order[a..e as usize];
        if cut > 1 && g.len() >= 2 * cut {
            // within a strength, order hands by which player holds them more often
            let mut v: Vec<(f32, u16)> = g.iter().map(|&i| (r[0][i as usize] / (r[0][i as usize] + r[1][i as usize] + 1e-9), i)).collect();
            v.sort_by(|x, y| x.0.total_cmp(&y.0));
            for (q, &(_, i)) in v.iter().enumerate() { of[i as usize] = (m + q * cut / v.len()) as u16; }
            m += cut;
        } else { for &i in g { of[i as usize] = m as u16; } m += 1; }
        a = e as usize;
    }
    // class against class: average over the hands really held, card conflicts included. Per class c' the hands of c need the mass of c' holding each card
    let w: Vec<f32> = (0..n).map(|i| r[0][i] + r[1][i] + 1e-7).collect();
    let mut wc = vec![0f32; m];
    let mut card = vec![0f32; m * 52];
    for i in 0..n { let c = of[i] as usize; wc[c] += w[i]; card[c * 52 + h.c[i].0 as usize] += w[i]; card[c * 52 + h.c[i].1 as usize] += w[i]; }
    let (mut mass, mut eq) = (vec![0f32; m * m], vec![0f32; m * m]);
    for a in 0..m { for b in 0..=a {
        let mut clash = 0f32;
        for q in 0..52 { clash += card[a * 52 + q] * card[b * 52 + q]; }
        // hands sharing both cards are the same hand and were counted twice
        if a == b { for i in 0..n { if of[i] as usize == a { clash -= w[i] * w[i]; } } }
        let v = (1.0 - clash / (wc[a] * wc[b])).max(0.0);
        mass[a * m + b] = v;
        mass[b * m + a] = v;
    } }
    let mut st = vec![0u32; m];
    for i in 0..n { st[of[i] as usize] = sd.strength[i]; }
    for a in 0..m { for b in 0..m { eq[a * m + b] = mass[a * m + b] * ((st[a] > st[b]) as i32 - (st[a] < st[b]) as i32) as f32; } }
    let rc = r.map(|r| { let mut v = vec![0f32; m]; for i in 0..n { v[of[i] as usize] += r[i]; } v });
    Classes { n: m, of, eq, mass, r: rc, h: Hands { board: vec![], n: m, c: vec![], idx: vec![] } }
}

/// How to split the work: coarse iterations, fine iterations, how old the fine solve pretends to be when it starts, and how strongly it holds on to the coarse regrets.
#[derive(Clone, Copy)]
pub struct Plan { pub coarse: usize, pub fine: usize, pub age: usize, pub keep: f32, pub cut: usize }

pub fn solve_river_fast<'a>(t: &'a Tree, h: &'a Hands, sd: &'a Showdown, stack: i32, r0: &[f32], r1: &[f32], p: Plan) -> Solver<'a> {
    let mut s = Solver::new(t, Board { h, sd: Some(sd), eq: None, mass: None, net: None }, stack, r0, r1);
    if p.coarse > 0 {
        let k = classes(h, sd, [r0, r1], p.cut);
        let mut c = Solver::new(t, Board { h: &k.h, sd: None, eq: Some(&k.eq), mass: Some(&k.mass), net: None }, stack, &k.r[0], &k.r[1]);
        c.run(Opts::label(p.coarse));
        for slot in 0..t.slots {
            let (from, to) = (&c.regret[slot * k.n..(slot + 1) * k.n], &mut s.regret[slot * h.n..(slot + 1) * h.n]);
            for (x, &j) in to.iter_mut().zip(&k.of) { *x = from[j as usize] * p.keep; }
        }
        s.start_at(p.age);
    }
    s.horizon = p.age + p.fine;
    s.run(Opts::label(p.fine));
    s.eval_average();
    s
}
