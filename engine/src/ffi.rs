//! C API for the Python training code. Boards are `nb` bytes each; outputs are caller-allocated.
use crate::{cards::*, feat, ranges, terminal::*};
use rayon::prelude::*;

unsafe fn boards<'a>(b: *const u8, nb: usize, n: usize) -> &'a [u8] { std::slice::from_raw_parts(b, nb * n) }

#[no_mangle]
pub extern "C" fn rr_nfeat() -> i32 { feat::F as i32 }

#[no_mangle]
pub unsafe extern "C" fn rr_features(b: *const u8, nb: usize, cnt: usize, out: *mut f32) {
    let n = (52 - nb) * (51 - nb) / 2;
    let o = std::slice::from_raw_parts_mut(out, cnt * n * feat::F);
    let bs = boards(b, nb, cnt);
    o.par_chunks_mut(n * feat::F).enumerate().for_each(|(i, o)| feat::features(&Hands::new(&bs[i * nb..(i + 1) * nb]), o));
}

/// Win-minus-lose all-in matrix, scaled to i16 (x 32000).
#[no_mangle]
pub unsafe extern "C" fn rr_equity(b: *const u8, nb: usize, cnt: usize, out: *mut f32) {
    let n = (52 - nb) * (51 - nb) / 2;
    let o = std::slice::from_raw_parts_mut(out, cnt * n * n);
    let bs = boards(b, nb, cnt);
    o.par_chunks_mut(n * n).enumerate().for_each(|(i, o)| o.copy_from_slice(&equity_matrix(&Hands::new(&bs[i * nb..(i + 1) * nb]))));
}

/// The two cards of every local hand, [cnt][n][2].
#[no_mangle]
pub unsafe extern "C" fn rr_hands(b: *const u8, nb: usize, cnt: usize, out: *mut u8) {
    let n = (52 - nb) * (51 - nb) / 2;
    let o = std::slice::from_raw_parts_mut(out, cnt * n * 2);
    let bs = boards(b, nb, cnt);
    o.par_chunks_mut(n * 2).enumerate().for_each(|(i, o)| for (j, &(x, y)) in Hands::new(&bs[i * nb..(i + 1) * nb]).c.iter().enumerate() { o[2 * j] = x; o[2 * j + 1] = y; });
}

/// Random training ranges (sum 1), [cnt][per][2][n], ordered by current strength / mean equity.
#[no_mangle]
pub unsafe extern "C" fn rr_ranges(b: *const u8, nb: usize, cnt: usize, per: usize, seed: u64, out: *mut f32, spr: *mut f32) {
    let n = (52 - nb) * (51 - nb) / 2;
    let o = std::slice::from_raw_parts_mut(out, cnt * per * 2 * n);
    let sp = std::slice::from_raw_parts_mut(spr, cnt * per);
    let bs = boards(b, nb, cnt);
    o.par_chunks_mut(per * 2 * n).zip(sp.par_chunks_mut(per)).enumerate().for_each(|(i, (o, sp))| {
        let mut r = Rng::new(seed.wrapping_mul(0x9E37_79B9).wrapping_add(i as u64));
        let h = Hands::new(&bs[i * nb..(i + 1) * nb]);
        let order = ranges::strength_order(&h);
        for (o, s) in o.chunks_mut(2 * n).zip(sp) {
            *s = ranges::random_spr(&mut r);
            for o in o.chunks_mut(n) { o.copy_from_slice(&ranges::random_range(&mut r, &h, &order)); }
        }
    });
}

/// One value-net query, for checking the Rust inference against the training code.
#[no_mangle]
pub unsafe extern "C" fn rr_net_eval(net: *const u8, nlen: usize, b: *const u8, nb: usize, r0: *const f32, r1: *const f32, spr: f32, out: *mut f32) {
    use crate::net::*;
    let net = Net::load(std::slice::from_raw_parts(net, nlen));
    let h = Hands::new(std::slice::from_raw_parts(b, nb));
    let n = h.n;
    let ctx = NetCtx::Board(net.bind(&h));
    let eq = equity_matrix(&h);
    let (mut r, mut o) = (vec![0f32; n * 16], vec![0f32; n * 16]);
    let (r0, r1) = (std::slice::from_raw_parts(r0, n), std::slice::from_raw_parts(r1, n));
    for i in 0..n { r[i * 16] = r1[i]; r[i * 16 + 1] = r0[i]; }
    ctx.eval(&h, &eq, &r, &mut o, 16, &[1.0], &[spr], 0, &mut Default::default());
    let out = std::slice::from_raw_parts_mut(out, 2 * n);
    for i in 0..n { out[i] = o[i * 16]; out[n + i] = o[i * 16 + 1]; }
}

#[no_mangle]
pub unsafe extern "C" fn rr_canonical(b: *mut u8, nb: usize, cnt: usize) {
    for c in std::slice::from_raw_parts_mut(b, nb * cnt).chunks_mut(nb) { let mut v = c.to_vec(); feat::canonical(&mut v); c.copy_from_slice(&v); }
}

/// The standard training tree for a stack-to-pot ratio, flattened. Each node is 8 floats:
/// kind (0 act, 1 fold, 2 all-in, 3 street end), player/loser, first child, children, parent, stake or pot (pots), stack behind (pots), 0.
#[no_mangle]
pub unsafe extern "C" fn rr_tree(spr: f32, out: *mut f32, cap: usize) -> usize { rr_tree_of(spr, 0, out, cap) }
/// The same for a river (`river` = 1).
#[no_mangle]
pub unsafe extern "C" fn rr_tree_of(spr: f32, river: usize, out: *mut f32, cap: usize) -> usize {
    use crate::tree::*;
    let sp = crate::gen::spec(spr, river > 0);
    let t = Tree::build(&sp);
    assert!(t.nodes.len() <= cap);
    let o = std::slice::from_raw_parts_mut(out, cap * 8);
    for (i, n) in t.nodes.iter().enumerate() {
        let r = &mut o[i * 8..i * 8 + 8];
        r.fill(0.0);
        r[4] = n.parent as f32;
        match n.kind {
            Kind::Act { player, first, n, .. } => { r[1] = player as f32; r[2] = first as f32; r[3] = n as f32; }
            Kind::Fold { loser, amt } => { r[0] = 1.0; r[1] = loser as f32; r[5] = amt / t.pot; }
            Kind::Show { amt } => { r[0] = 2.0; r[5] = amt / t.pot; }
            Kind::Leaf { pot } => { r[0] = 3.0; r[5] = pot / t.pot; r[6] = (sp.stack - n.bets[0]) as f32 / t.pot; }
        }
    }
    t.nodes.len()
}

/// Reference solve on the CPU, for checking the GPU solver.
#[no_mangle]
pub unsafe extern "C" fn rr_solve(net: *const u8, nlen: usize, b: *const u8, nb: usize, r0: *const f32, r1: *const f32, spr: f32, iters: usize, out: *mut f32) {
    use crate::{gen::*, net::*, solver::*};
    let net = Net::load(std::slice::from_raw_parts(net, nlen));
    let h = Hands::new(std::slice::from_raw_parts(b, nb));
    let (n, eq) = (h.n, equity_matrix(&h));
    let ctx = NetCtx::Board(net.bind(&h));
    let s = solve_net(&h, &eq, &ctx, spr, [std::slice::from_raw_parts(r0, n).to_vec(), std::slice::from_raw_parts(r1, n).to_vec()], Opts::n(iters));
    let o = std::slice::from_raw_parts_mut(out, 2 * n);
    o[..n].copy_from_slice(&s.v[0]);
    o[n..].copy_from_slice(&s.v[1]);
}

/// Showdown strength (higher wins) of every hand on complete boards: b [cnt][5] -> out [cnt][1081].
#[no_mangle]
pub unsafe extern "C" fn rr_strength(b: *const u8, cnt: usize, out: *mut i32) {
    let b = std::slice::from_raw_parts(b, cnt * 5);
    for i in 0..cnt {
        let bd = &b[i * 5..i * 5 + 5];
        let h = Hands::new(bd);
        let m = mask(bd);
        let o = std::slice::from_raw_parts_mut(out.add(i * h.n), h.n);
        for (x, &(p, q)) in o.iter_mut().zip(&h.c) { *x = eval(m | bit(p) | bit(q)) as i32; }
    }
}

/// Quick features of two given hands on each board: hands are [cnt][4] cards, out [cnt][2][F].
#[no_mangle]
pub unsafe extern "C" fn rr_fast(b: *const u8, nb: usize, cnt: usize, hands: *const u8, out: *mut f32) {
    let hs = std::slice::from_raw_parts(hands, cnt * 4);
    let o = std::slice::from_raw_parts_mut(out, cnt * 2 * feat::F);
    let bs = boards(b, nb, cnt);
    o.par_chunks_mut(2 * feat::F).enumerate().for_each(|(i, o)| {
        let h = Hands::new(&bs[i * nb..(i + 1) * nb]);
        let mut f = vec![0f32; h.n * feat::F];
        feat::fast(&h, &mut f);
        for q in 0..2 { let k = combo_index(hs[4 * i + 2 * q], hs[4 * i + 2 * q + 1]); let j = h.c.iter().position(|&c| combo_index(c.0, c.1) == k).unwrap(); o[q * feat::F..(q + 1) * feat::F].copy_from_slice(&f[j * feat::F..(j + 1) * feat::F]); }
    });
}
