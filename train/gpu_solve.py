"""Batched one-street CFR on the GPU: X spots (B boards x G situations) sharing one stack-to-pot ratio.

Same algorithm and tree as engine/src/solver.rs. The game-tree bookkeeping runs in one Metal kernel, one thread per
hand; the value net and all-in equities are ordinary matrix products in half precision.
`python gpu_solve.py check NET` compares it with the Rust solver."""
import ctypes, json, struct, sys, time
import mlx.core as mx, numpy as np
import rr, net as netm

def load_net(path):
    raw = open(path + ".rrn", "rb").read(); hl = struct.unpack("<I", raw[4:8])[0]
    T = netm.Net(**json.loads(raw[8:8 + hl])["cfg"]); T.load_weights(path + ".safetensors"); mx.eval(T.parameters()); return T

class Tree:
    """The engine's training tree for one stack-to-pot ratio, as flat arrays in breadth-first order."""
    def __init__(s, spr):
        o = np.zeros((4096, 8), np.float32); rr.L.rr_tree.restype = ctypes.c_size_t
        n = rr.L.rr_tree(ctypes.c_float(spr), rr._p(o), rr.sz(4096)); o = o[:n]; s.n, s.spr = n, spr
        s.kind = o[:, 0].astype(int); s.term = np.where(s.kind != 0)[0]; s.leaf = np.where(s.kind == 3)[0]; s.show = np.where(s.kind == 2)[0]; s.nleaf = len(s.leaf)
        s.leaf_t = np.searchsorted(s.term, s.leaf); s.show_t = np.searchsorted(s.term, s.show)
        idx = np.zeros((n, 6), np.int32); amt = np.zeros((2, n), np.float32); s.slots = [0, 0]
        for i in range(n):                 # kind, player, first child, options, own-slot base, terminal index
            idx[i, :4] = o[i, 0], o[i, 1], o[i, 2], o[i, 3]
            if s.kind[i] == 0: q = int(o[i, 1]); idx[i, 4] = s.slots[q]; s.slots[q] += int(o[i, 3])
            else: idx[i, 5] = np.searchsorted(s.term, i); idx[i, 4] = np.searchsorted(s.leaf if s.kind[i] == 3 else s.show, i)
            for p in (0, 1): amt[p, i] = (-o[i, 5] if s.kind[i] == 1 and int(o[i, 1]) == p else o[i, 5])
        s.idx, s.amt = mx.array(idx), [mx.array(a) for a in amt]
        s.leaf_pot, s.leaf_spr = o[s.leaf, 5], o[s.leaf, 6] / o[s.leaf, 5]

f16 = mx.float16

# One thread = one hand of one situation: it walks the whole tree in local memory, so the big arrays are touched once.
# MODE 0: learn (update regrets, average, and emit new reaches); 1: emit reaches of the average strategy; 2: value of the average strategy.
_walk = """
    uint h = thread_position_in_grid.x, x = thread_position_in_grid.y, n = r0_shape[2], G = r0_shape[1];
    uint b = x / G, g = x % G; const int N = idx_shape[0], T = tn[0];
    float S[SP], v[NN], rp[NN];
    size_t at = (size_t(x) * n + h) * SP, rt = size_t(x) * n + h;
    #define KIND(i) idx[(i) * 6]
    #define MINE(i) (KIND(i) == 0 && idx[(i) * 6 + 1] == P)
    #define FIRST(i) idx[(i) * 6 + 2]
    #define CNT(i) idx[(i) * 6 + 3]
    #define SLOT(i) idx[(i) * 6 + 4]
    #define TERM(t) (((size_t(b) * T + (t)) * G + g) * n + h)
    for (int i = 0; i < N; i++) if (MINE(i)) {
        int s = SLOT(i), c = CNT(i); float z = 0;
        if (MODE != 0) { for (int j = 0; j < c; j++) z += Q[at + s + j]; if (z > 1e-20f) { for (int j = 0; j < c; j++) S[s + j] = Q[at + s + j] / z; continue; } z = 0; }
        for (int j = 0; j < c; j++) z += R[at + s + j];
        for (int j = 0; j < c; j++) S[s + j] = z > 1e-12f ? R[at + s + j] / z : 1.0f / c;
    }
    rp[0] = r0[rt];
    #define PUSH for (int i = 0; i < N; i++) if (KIND(i) == 0) { bool m = idx[i * 6 + 1] == P; for (int j = 0; j < CNT(i); j++) rp[FIRST(i) + j] = m ? rp[i] * S[SLOT(i) + j] : rp[i]; }
    #define EMIT for (int i = 0; i < N; i++) if (KIND(i) != 0) reach[TERM(idx[i * 6 + 5])] = rp[i];
    if (MODE == 1) { PUSH EMIT return; }
    for (int i = N - 1; i >= 0; i--) {
        int k = KIND(i);
        if (k == 0) { bool m = idx[i * 6 + 1] == P; float z = 0; for (int j = 0; j < CNT(i); j++) z += v[FIRST(i) + j] * (m ? S[SLOT(i) + j] : 1.0f); v[i] = z; }
        else if (k == 2) v[i] = amt[i] * eqv[((size_t(b) * tn[1] + SLOT(i)) * G + g) * n + h];
        else { float q = amt[i] * mass[TERM(idx[i * 6 + 5])]; v[i] = k == 1 ? q : q * ev[((size_t(b) * tn[2] + SLOT(i)) * G + g) * n + h]; }
    }
    if (MODE == 2) { reach[rt] = v[0]; return; }
    PUSH
    for (int i = 0; i < N; i++) if (MINE(i)) {
        int s = SLOT(i), c = CNT(i); float z = 0, nr[8];
        for (int j = 0; j < c; j++) {
            Qo[at + s + j] = Q[at + s + j] + hp[1] * S[s + j] * rp[i];
            nr[j] = max(R[at + s + j] * hp[0] + v[FIRST(i) + j] - v[i], 0.0f); Ro[at + s + j] = nr[j]; z += nr[j];
        }
        for (int j = 0; j < c; j++) S[s + j] = z > 1e-12f ? nr[j] / z : 1.0f / c;
    }
    PUSH EMIT
"""
_in = ["R", "Q", "r0", "mass", "eqv", "ev", "idx", "amt", "hp", "tn"]
_learn = mx.fast.metal_kernel(name="rr_learn", input_names=_in, output_names=["Ro", "Qo", "reach"], source=_walk)
_avg = mx.fast.metal_kernel(name="rr_avg", input_names=_in, output_names=["reach"], source=_walk.replace("Qo[at + s + j] =", "S[0] =").replace("Ro[at + s + j] = nr[j];", ""))
_mass = mx.fast.metal_kernel(name="rr_mass", input_names=["r", "c"], output_names=["m"], source="""
    uint k = thread_position_in_grid.x, b = thread_position_in_grid.y, K = r_shape[1], n = r_shape[2];
    size_t at = (size_t(b) * K + k) * n, ct = size_t(b) * n * 2; float cs[52]; for (int i = 0; i < 52; i++) cs[i] = 0; float t = 0;
    for (uint i = 0; i < n; i++) { float x = r[at + i]; t += x; cs[c[ct + 2 * i]] += x; cs[c[ct + 2 * i + 1]] += x; }
    for (uint i = 0; i < n; i++) m[at + i] = max(t - cs[c[ct + 2 * i]] - cs[c[ct + 2 * i + 1]] + r[at + i], 0.0f);
""")
def mass(c, r):   # r [B,K,n]: total weight of each range that shares no card with each hand
    B, K, n = r.shape; return _mass(inputs=[r, c], grid=(K, B, 1), threadgroup=(min(K, 32), 1, 1), output_shapes=[r.shape], output_dtypes=[mx.float32])[0]

class GpuSolver:
    def __init__(s, T):
        s.T = T; s.w = {k: v.astype(f16) for k, v in __import__("mlx.utils", fromlist=["x"]).tree_flatten(T.parameters())}

    def _half(s):
        if not hasattr(s, "T16"): s.T16 = netm.Net(**s.T.cfg); s.T16.fast = True; s.T16.update(__import__("mlx.utils", fromlist=["x"]).tree_map(lambda x: x.astype(f16), s.T.parameters()))
        return s.T16
    def _lin(s, name, x): return x @ s.w[name + ".weight"].T + s.w[name + ".bias"]

    def leaf_ev(s, t, rs, ms, ctx):
        """The value net at every street-end leaf: EV per hand (pots) for both players. rs, ms: terminal reaches and masses."""
        T = s.T; d, K = T.cfg["d"], T.cfg["hist"]; B, _, G, n = rs[0].shape; Y = t.nleaf * G; li = mx.array(t.leaf_t.astype(np.int32)); r = []; eq = [None] * 2; m = [None] * 2
        for q in (0, 1):
            x = mx.take(rs[q], li, axis=1).reshape(B, Y, n); z = x.sum(-1, keepdims=True); iz = mx.where(z > 1e-12, 1 / mx.maximum(z, 1e-12), 0); x = mx.where(z > 1e-12, x * iz, 1.0 / n); r.append(x)
            m[1 - q] = mx.where(z > 1e-12, mx.take(ms[1 - q], li, axis=1).reshape(B, Y, n) * iz, mass(ctx["c"], x))
            e = (x * 256).astype(f16) @ ctx["M"]; eq[1 - q] = mx.where(m[1 - q] > 1e-5, e.astype(mx.float32) / 256 / mx.maximum(m[1 - q], 1e-5), 0)
        phi = ctx["phi"]; pool = lambda x: ((x * 256).astype(f16) @ phi[0]).astype(mx.float32) / 256
        f = [pool(x) for x in r]
        if T.cfg["eqpool"]: f += [pool(r[p] * eq[p]) for p in (0, 1)]
        if K: f += [netm.hist(r[p], eq[p], K) * 4 for p in (0, 1)]
        sf = netm.spr_feats(mx.array(t.leaf_spr)); f += [mx.broadcast_to(ctx["bf"][:, None], (B, Y, 52)), mx.broadcast_to(mx.repeat(sf, G, 0)[None], (B, Y, sf.shape[-1]))]
        x = netm.nn.relu(s._lin("c0", mx.concatenate(f, -1).astype(f16)))
        for i in range(T.cfg["blocks"]):
            y = netm.nn.relu(s._lin(f"bl.{i}", x)); x = x + (s._lin(f"bl2.{i}", y) if T.cfg["res2"] else y)
        o = s._lin("out", x).reshape(B, Y, 2, -1); v = []; num = 0; den = 0
        if T.cfg.get("act"): mini = s._half().mini(x, phi[0], mx.stack(eq, 2), mx.stack(m, 2), mx.stack(r, 2), lambda y: (((y * 256).astype(f16) @ ctx["M"]).astype(mx.float32) / 256, mass(ctx["c"], y)))
        for p in (0, 1):
            q = o[:, :, p]; e = eq[p]
            y = 0.5 * e + (q[..., :d] @ phi[1]).astype(mx.float32) + e * (q[..., d:2 * d] @ phi[2]).astype(mx.float32) + netm.poly_apply(e, q[..., 2 * d:].astype(mx.float32))
            if T.cfg.get("act"): y = y + mini[:, :, p]
            w = r[p] * m[p]; num = num + (y * w).sum(-1, keepdims=True); den = den + w.sum(-1, keepdims=True); v.append(y)
        sh = num / mx.maximum(den, 1e-9); return [(v[p] - sh).reshape(B, t.nleaf, G, n) for p in (0, 1)]

    def _facing(s, t, r, ctx):  # from one player's terminal reaches: what the other player faces (mass everywhere, equity where all in)
        B, TT, G, n = r.shape; m = mass(ctx["c"], r.reshape(B, TT * G, n)).reshape(r.shape)
        if not len(t.show): return m, mx.zeros((1,))
        x = mx.take(r, mx.array(t.show_t.astype(np.int32)), axis=1).reshape(B, -1, n); z = mx.maximum(x.max(-1, keepdims=True), 1e-20)
        return m, (((x / z).astype(f16) @ ctx["M"]).astype(mx.float32) * z).reshape(B, -1, G, n)

    def solve(s, boards, r, spr, iters=120, every=1, alpha=1.0, gamma=30.0, M=None, f=None, rise=2.0, skip=0.0, snap=0):
        """boards [B,nb]; r [B,G,2,n]; returns EV per hand [B,G,2,n], leaf reaches (p0, p1) [B,Nl,G,n], and the tree."""
        B, G, _, n = r.shape; t = Tree(float(spr)); TT = len(t.term)
        f = rr.features(boards) if f is None else f; M = rr.equity(boards) if M is None else M; c = mx.array(rr.hands(boards))
        ctx = dict(c=c, M=mx.array(M).astype(f16).swapaxes(1, 2), bf=mx.array(f[:, 0, 52:104])); a, b_, c_ = s.T.encode(mx.array(f)); ctx["phi"] = [a.astype(f16), b_.astype(f16).swapaxes(1, 2), c_.astype(f16).swapaxes(1, 2)]
        r = mx.array(r); r = r / r.sum(-1, keepdims=True); r0 = [mx.contiguous(r[:, :, p]) for p in (0, 1)]; tn = mx.array([TT, len(t.show), t.nleaf], dtype=mx.int32)
        R = [mx.zeros((B, G, n, k)) for k in t.slots]; Q = [mx.zeros((B, G, n, k)) for k in t.slots]; one = mx.zeros((1,)); tshape = (B, TT, G, n)
        def run(kern, p, mode, m, e, ev, hp, outs):
            return kern(inputs=[R[p], Q[p], r0[p], m, e, ev, t.idx, t.amt[p], hp, tn], template=[("P", p), ("MODE", mode), ("SP", t.slots[p]), ("NN", t.n)], grid=(n, B * G, 1), threadgroup=(32, 4, 1), output_shapes=outs, output_dtypes=[mx.float32] * len(outs))
        hp0 = mx.array([0.0, 0.0]); rs = [run(_avg, p, 1, one, one, one, hp0, [tshape])[0] for p in (0, 1)]; skip = int(iters * skip)
        fc = [s._facing(t, rs[1], ctx), s._facing(t, rs[0], ctx)]            # fc[p]: what p faces
        for i in range(1, iters + 1):
            ta = i ** (alpha + rise * i / iters); hp = mx.array([ta / (ta + 1), (max(0, i - skip) / iters) ** gamma])
            if i <= 10 or i % every == 0: ev = s.leaf_ev(t, rs, [fc[0][0], fc[1][0]], ctx)
            for p in (0, 1):
                R[p], Q[p], rs[p] = run(_learn, p, 0, fc[p][0], fc[p][1], ev[p], hp, [R[p].shape, Q[p].shape, tshape]); fc[1 - p] = s._facing(t, rs[p], ctx)
            if i == snap: s.snap = [mx.take(rs[p], mx.array(t.leaf_t.astype(np.int32)), axis=1) for p in (0, 1)]; mx.eval(s.snap)   # what the net is asked mid-solve, before strategies settle
            if i % 2 == 0: mx.async_eval(R, Q, rs, fc)
            if i % 16 == 0: mx.eval(R, Q)
        rs = [run(_avg, p, 1, one, one, one, hp0, [tshape])[0] for p in (0, 1)]; fc = [s._facing(t, rs[1], ctx), s._facing(t, rs[0], ctx)]; ev = s.leaf_ev(t, rs, [fc[0][0], fc[1][0]], ctx); out = []
        for p in (0, 1):
            v = run(_avg, p, 2, fc[p][0], fc[p][1], ev[p], hp0, [(B, G, n)])[0]; m = mass(c, r0[1 - p]); out.append(mx.where(m > 1e-6, v / mx.maximum(m, 1e-6), 0))
        li = mx.array(t.leaf_t.astype(np.int32)); out = mx.stack(out, 2); lr = [mx.take(rs[p], li, axis=1) for p in (0, 1)]; mx.eval(out, lr); return np.array(out), lr, t

if __name__ == "__main__":
    path = sys.argv[2]; T = load_net(path); S = GpuSolver(T); rng = np.random.default_rng(3); raw = open(path + ".rrn", "rb").read(); G = 4
    b = np.stack([rng.permutation(52)[:4] for _ in range(4)]).astype(np.uint8); r, _ = rr.ranges(b, G, 11); w = r / r.sum(-1, keepdims=True)
    for spr in (0.7, 4.0, 40.0):
        n = r.shape[-1]; e = []; N = []
        for it in (20, 300):
            v, _, t = S.solve(b, r, spr, iters=it, alpha=1.5, gamma=4.0, rise=0.0, skip=0.25)   # the schedule rr_solve uses
            for i in range(3):
                def cpu(k, eps=0.0):
                    o = np.empty((2, n), np.float32); x = b[i].copy(); q = (r[i, 1] * (1 + eps * np.random.default_rng(1).normal(size=r[i, 1].shape))).astype(np.float32); a0, a1 = q[0].copy(), q[1].copy()
                    rr.L.rr_solve(raw, rr.sz(len(raw)), rr._p(x), rr.sz(4), rr._p(a0), rr._p(a1), ctypes.c_float(spr), rr.sz(k), rr._p(o)); return o
                o = cpu(it); e.append((np.abs(o - v[i, 1]) * w[i, 1]).sum(-1).mean()); N.append((np.abs(o - cpu(it, 1e-6)) * w[i, 1]).sum(-1).mean())
        print(f"spr {spr}: {t.n} nodes; gpu vs cpu, 20 iterations {np.mean(e[:3]):.5f}, 300 iterations {np.mean(e[3:]):.5f} pots; cpu vs itself nudged by 1e-6: {np.mean(N[:3]):.5f}, {np.mean(N[3:]):.5f}", flush=True)
    for B, G in ((32, 4), (64, 4), (64, 8)):
        b = np.stack([rng.permutation(52)[:4] for _ in range(B)]).astype(np.uint8); r, _ = rr.ranges(b, G, 12); f, M = rr.features(b), rr.equity(b)
        for spr in (1.0, 8.0, 40.0): t0 = time.time(); S.solve(b, r, spr, iters=120, f=f, M=M); print(f"B {B} G {G} spr {spr}: {B * G / (time.time() - t0):.0f} solves/s", flush=True)
