// Label error against processor time, for the plain solver and for coarse-to-fine.   coarsetest <river spots.bin> <count> [min spr]
use engine::{cards::*, coarse::*, gen::*, net::*, ranges::normalise, solver::*, terminal::*, tree::*};
use rayon::prelude::*;
fn cpu() -> f64 { let mut t = [0i64; 2]; extern "C" { fn clock_gettime(c: i32, t: *mut i64) -> i32; } unsafe { clock_gettime(if cfg!(target_os = "macos") { 16 } else { 3 }, t.as_mut_ptr()); } t[0] as f64 + t[1] as f64 * 1e-9 }
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (b, cnt, n) = (std::fs::read(&a[1]).unwrap(), a[2].parse::<usize>().unwrap(), 1081usize);
    let lo: f32 = a.get(3).map(|x| x.parse().unwrap()).unwrap_or(0.0);
    let rec = 12 + 8 * n;
    let spr = |k: usize| f32::from_le_bytes(b[k * rec + 8..k * rec + 12].try_into().unwrap());
    let all: Vec<usize> = (0..b.len() / rec).filter(|&k| spr(k) >= lo).collect();
    let pick: Vec<usize> = (0..cnt).map(|i| all[i * (all.len() / cnt)]).collect();
    let mut plans: Vec<(String, Plan)> = [50usize, 100, 200, 400, 800].iter().map(|&i| (format!("plain {i}"), Plan { coarse: 0, fine: i, age: 0, keep: 0.0, cut: 1 })).collect();
    for spec in a.get(4).map(|s| s.as_str()).unwrap_or("400,25,25,1,1;400,50,25,1,1;400,100,25,1,1;400,50,10,0.3,1;400,50,50,1,1;400,50,100,1,1;400,50,25,1,3;400,100,50,1,3").split(';') {
        let v: Vec<f32> = spec.split(',').map(|x| x.parse().unwrap()).collect();
        plans.push((format!("coarse {} + fine {}, age {}, keep {}, split {}", v[0], v[1], v[2], v[3], v[4]), Plan { coarse: v[0] as usize, fine: v[1] as usize, age: v[2] as usize, keep: v[3], cut: v[4] as usize }));
    }
    let r: Vec<Vec<[f64; 3]>> = pick.par_iter().map(|&k| {
        let x = &b[k * rec..][..rec];
        let h = Hands::new(&x[..5]);
        let sd = Showdown::new(&h);
        let mut rg = [0, 1].map(|p| (0..n).map(|i| from_f16(u16::from_le_bytes([x[12 + 2 * (p * n + i)], x[13 + 2 * (p * n + i)]]))).collect::<Vec<f32>>());
        for v in &mut rg { normalise(v); }
        let sp = spec(spr(k), true);
        let t = Tree::build(&sp);
        let go = |p: Plan| { let c = cpu(); let mut s = solve_river_fast(&t, &h, &sd, sp.stack, &rg[0], &rg[1], p); let c = cpu() - c; let e = s.exploitability() as f64; ([evs(&h, s.cfv_at(0, 0), &rg[1]), evs(&h, s.cfv_at(1, 0), &rg[0])], c, e) };
        let truth = go(Plan { coarse: 0, fine: 10000, age: 0, keep: 0.0, cut: 1 }).0;
        plans.iter().map(|(_, p)| { let (v, c, e) = go(*p); [(0..2).map(|p| (0..n).map(|i| (rg[p][i] * (v[p][i] - truth[p][i]).abs()) as f64).sum::<f64>()).sum::<f64>() / 2.0, c, e] }).collect()
    }).collect();
    println!("{cnt} rivers, median stack/pot {:.1}", { let mut v: Vec<f32> = pick.iter().map(|&k| spr(k)).collect(); v.sort_by(|a, b| a.total_cmp(b)); v[cnt / 2] });
    for (j, (nm, _)) in plans.iter().enumerate() { let m = |q: usize| r.iter().map(|x| x[j][q]).sum::<f64>() / cnt as f64; println!("{nm:52} value error {:.5}   {:6.1} ms   unsolved {:.2}% of pot", m(0), 1000.0 * m(1), 100.0 * m(2)); }
}
