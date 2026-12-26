// How much do hand values change when the training game offers more bet sizes?   menu <river spots.bin> <count>
use engine::{cards::*, gen::*, net::*, ranges::normalise, solver::*, terminal::*, tree::*};
use rayon::prelude::*;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (b, cnt, n) = (std::fs::read(&a[1]).unwrap(), a[2].parse::<usize>().unwrap(), 1081usize);
    let rec = 12 + 8 * n;
    let total = b.len() / rec;
    let menus: Vec<(&str, Vec<Vec<f32>>, u8)> = vec![
        ("ours in training: .33 .75 1.5 | .75 | 1", gen_sizes(), 3),
        ("supremus: .33 .5 .75 1 1.25 2 | .25 .5 1 | .25", vec![vec![0.33, 0.5, 0.75, 1.0, 1.25, 2.0], vec![0.25, 0.5, 1.0], vec![0.25], vec![1.0]], 4),
        ("our live river: .25 .5 .75 1 1.5 2.5 | .4 .75 1.25 | .6 1", vec![vec![0.25, 0.5, 0.75, 1.0, 1.5, 2.5], vec![0.4, 0.75, 1.25], vec![0.6, 1.0], vec![1.0]], 4),
        ("cheap: .25 .5 1 2 | .5 1 | 1", vec![vec![0.25, 0.5, 1.0, 2.0], vec![0.5, 1.0], vec![1.0]], 3),
        ("cheap: .33 .75 1.5 | .5 1 | 1", vec![vec![0.33, 0.75, 1.5], vec![0.5, 1.0], vec![1.0]], 3),
        ("reference: .15 .25 .4 .6 .8 1 1.4 2 3 5 | .3 .6 1 1.7 | .5 1 | 1", vec![vec![0.15, 0.25, 0.4, 0.6, 0.8, 1.0, 1.4, 2.0, 3.0, 5.0], vec![0.3, 0.6, 1.0, 1.7], vec![0.5, 1.0], vec![1.0]], 4),
    ];
    let k_ref = menus.len() - 1;
    let r: Vec<(f32, Vec<[f64; 3]>)> = (0..cnt).into_par_iter().map(|k| {
        let x = &b[(k * (total / cnt)) * rec..][..rec];
        let h = Hands::new(&x[..5]);
        let sd = Showdown::new(&h);
        let spr = f32::from_le_bytes(x[8..12].try_into().unwrap());
        let mut rg = [0, 1].map(|p| (0..n).map(|i| from_f16(u16::from_le_bytes([x[12 + 2 * (p * n + i)], x[13 + 2 * (p * n + i)]]))).collect::<Vec<f32>>());
        for v in &mut rg { normalise(v); }
        let v: Vec<([Vec<f32>; 2], usize)> = menus.iter().map(|(_, s, m)| {
            let sp = Spec { sizes: s.clone(), max_raises: *m as _, ..spec(spr, true) };
            let t = Tree::build(&sp);
            let mut s = Solver::new(&t, Board { h: &h, sd: Some(&sd), eq: None, mass: None, net: None }, sp.stack, &rg[0], &rg[1]);
            s.run(Opts::label(1200));
            s.eval_average();
            ([evs(&h, s.cfv_at(0, 0), &rg[1]), evs(&h, s.cfv_at(1, 0), &rg[0])], t.nodes.len())
        }).collect();
        (spr, v.iter().map(|(x, nodes)| {
            let d = |p: usize| (0..n).map(|i| (rg[p][i] * (x[p][i] - v[k_ref].0[p][i]).abs()) as f64).sum::<f64>();
            let u = |p: usize| (0..n).map(|i| ((x[p][i] - v[k_ref].0[p][i]).abs()) as f64).sum::<f64>() / n as f64;
            [(d(0) + d(1)) / 2.0, (u(0) + u(1)) / 2.0, *nodes as f64]
        }).collect())
    }).collect();
    println!("{cnt} river spots; how far each menu's hand values are from a very rich game (pots)");
    for (j, (nm, ..)) in menus.iter().enumerate() {
        let m = |q: usize, lo: f32, hi: f32| { let v: Vec<f64> = r.iter().filter(|x| x.0 >= lo && x.0 < hi).map(|x| x.1[j][q]).collect(); v.iter().sum::<f64>() / v.len().max(1) as f64 };
        println!("{nm:70} {:.4}  all hands {:.4}  nodes {:4.0}   by stack/pot <1 {:.4}  1-4 {:.4}  4-15 {:.4}  >15 {:.4}", m(0, 0., 1e9), m(1, 0., 1e9), m(2, 0., 1e9), m(0, 0., 1.), m(0, 1., 4.), m(0, 4., 15.), m(0, 15., 1e9));
    }
}
