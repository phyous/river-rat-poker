// Which iteration scheme gives the most accurate river answers for the time?   riverconv <river spots.bin> <count>
use engine::{cards::*, gen::*, net::*, ranges::normalise, solver::*, terminal::*};
use rayon::prelude::*;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (b, cnt, n) = (std::fs::read(&a[1]).unwrap(), a[2].parse::<usize>().unwrap(), 1081usize);
    let rec = 12 + 8 * n;
    let total = b.len() / rec;
    let sch: Vec<(&str, Box<dyn Fn(usize) -> Opts + Sync>)> = vec![
        ("now", Box::new(|i| Opts::n(i))),
        ("alpha 1+1", Box::new(|i| Opts { alpha: 1.0, rise: 1.0, gamma: 30.0, skip: 0, ..Opts::n(i) })),
        ("alpha 1+2", Box::new(|i| Opts { alpha: 1.0, rise: 2.0, gamma: 30.0, skip: 0, ..Opts::n(i) })),
        ("alpha 1+3", Box::new(|i| Opts { alpha: 1.0, rise: 3.0, gamma: 30.0, skip: 0, ..Opts::n(i) })),
        ("alpha 0.5+1", Box::new(|i| Opts { alpha: 0.5, rise: 1.0, gamma: 30.0, skip: 0, ..Opts::n(i) })),
        ("alpha 0.5+2", Box::new(|i| Opts { alpha: 0.5, rise: 2.0, gamma: 30.0, skip: 0, ..Opts::n(i) })),
        ("alpha 0.5+3", Box::new(|i| Opts { alpha: 0.5, rise: 3.0, gamma: 30.0, skip: 0, ..Opts::n(i) })),
        ("alpha 0+2", Box::new(|i| Opts { alpha: 0.0, rise: 2.0, gamma: 30.0, skip: 0, ..Opts::n(i) })),
        ("alpha 0+3", Box::new(|i| Opts { alpha: 0.0, rise: 3.0, gamma: 30.0, skip: 0, ..Opts::n(i) })),
        ("alpha 0+4", Box::new(|i| Opts { alpha: 0.0, rise: 4.0, gamma: 30.0, skip: 0, ..Opts::n(i) })),
    ];
    let its = [75usize, 150, 300, 600];
    let r: Vec<Vec<f64>> = (0..cnt).into_par_iter().map(|k| {
        let x = &b[(k * (total / cnt)) * rec..][..rec];
        let h = Hands::new(&x[..5]);
        let sd = Showdown::new(&h);
        let spr = f32::from_le_bytes(x[8..12].try_into().unwrap());
        let mut rg = [0, 1].map(|p| (0..n).map(|i| from_f16(u16::from_le_bytes([x[12 + 2 * (p * n + i)], x[13 + 2 * (p * n + i)]]))).collect::<Vec<f32>>());
        for v in &mut rg { normalise(v); }
        let go = |o: Opts| solve_river(&h, &sd, spr, rg.clone(), o).v;
        let truth = go(Opts::n(12000));
        let err = |v: &[Vec<f32>; 2]| (0..2).map(|p| (0..n).map(|i| (rg[p][i] * (v[p][i] - truth[p][i]).abs()) as f64).sum::<f64>()).sum::<f64>() / 2.0;
        let mut o = vec![err(&go(Opts { gamma: 2.0, ..Opts::n(12000) }))];
        for (_, f) in &sch {
            let v: Vec<[Vec<f32>; 2]> = its.iter().map(|&i| go(f(i))).collect();
            for x in &v { o.push(err(x)); }
            for w in v.windows(2) { o.push(err(&[0, 1].map(|p| (0..n).map(|i| 0.7 * w[1][p][i] + 0.3 * w[0][p][i]).collect::<Vec<f32>>()))); }
        }
        o
    }).collect();
    let m = |j: usize| r.iter().map(|x| x[j]).sum::<f64>() / cnt as f64;
    println!("two 12,000-iteration schemes differ by {:.5}; {cnt} spots; error at {its:?} iterations, then blended 70/30 from each neighbouring pair:", m(0));
    for (s, (nm, _)) in sch.iter().enumerate() { println!("{nm:28} {}", (0..2 * its.len() - 1).map(|i| format!("{:.5}", m(1 + s * (2 * its.len() - 1) + i))).collect::<Vec<_>>().join("  ")); }
}
