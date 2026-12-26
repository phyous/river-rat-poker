"""Trainer 2: everything lives in GPU memory; equities, masses and hand features are computed once, up front.
python train2.py river|turn|flop OUT --data P[,P...] [--mix ..] --steps N"""
import argparse, concurrent.futures as cf, glob, json, time
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as opt, numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten
import rr, net, fast
ap = argparse.ArgumentParser(); ap.add_argument("street"); ap.add_argument("out"); ap.add_argument("--data"); ap.add_argument("--mix"); ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--init")
for k, v in dict(d=128, enc=128, w=512, blocks=2, hist=16, eqpool=1, tie=1, hand=0, refine=0, kn=0, own=0, act=0, opts=4, rounds=1, boards=256, seed=0, half=1).items(): ap.add_argument("--" + k, type=int, default=v)
for k, v in dict(lr=1.5e-3, mlr=0.02, rw=0.8, delta=0.015, wd=0.0).items(): ap.add_argument("--" + k, type=float, default=v)
ap.add_argument("--max", default="400000", help="most situations per source, or one number for each"); ap.add_argument("--opt", default="muon"); a = ap.parse_args(); NB = dict(river=5, turn=4, flop=3)[a.street]; n = rr.nhand(NB); G = 4; t0 = time.time(); f16 = mx.float16; HP = mx.bfloat16 if a.half else mx.float32
mx.random.seed(a.seed)

class Data:
    """One source: groups of four situations on one board. Board features are stored once per distinct board."""
    def __init__(s, pattern, most):
        dt = rr.Shards("/nonexistent", NB).dt; fs = sorted(glob.glob(pattern)); np.random.default_rng(1).shuffle(fs); fs = fs[-1:] + fs[:-1]; D, k = [], 0
        for f in fs:
            x = np.memmap(f, dt, "r"); x = x[: len(x) // G * G]; D.append(x); k += len(x)
            if k >= most: break
        s.nb = min(k, most) // G; s.n = s.nb * G; b = np.concatenate([np.array(x["b"][::G, :NB]) for x in D])[: s.nb]; ub, gi = np.unique(b, axis=0, return_inverse=True); gi = gi.reshape(-1); U = len(ub)
        start = np.cumsum([0] + [len(x) // G for x in D]); at = lambda g: (lambda f: D[f][(g - start[f]) * G:(g - start[f]) * G + G])(int(np.searchsorted(start, g, "right") - 1))
        rest, cd, bf = [], [], []
        def feat(i): q = ub[i:i + 256]; f = rr.features(q); return f[:, :, 104:].astype(np.float16), fast.cards_of(f), f[:, 0, 52:104], rr.hands(q), f[:, :, 118]
        hands, st = [], []
        with cf.ThreadPoolExecutor(4) as ex:
            for r_, c_, b_, h_, s_ in ex.map(feat, range(0, U, 256)): rest.append(mx.array(r_)); cd.append(mx.array(c_)); bf.append(mx.array(b_)); hands.append(h_); st.append(s_); mx.eval(rest[-1], cd[-1], bf[-1])
        s.M = None
        if a.act and NB < 5:     # all-in equity of every hand pair, one byte each (turn equities are whole 44ths), kept on the GPU
            Q = []; sc = 44.0 if NB == 4 else 1.0
            for i in range(0, U, 64): x = mx.array(rr.equity(ub[i:i + 64])); Q.append(mx.round(x * sc).astype(mx.int8) if NB == 4 else x.astype(f16)); mx.eval(Q[-1])
            s.M = mx.concatenate(Q); mx.eval(s.M); del Q
        s.rest, s.cd, s.bf = (mx.concatenate(z) for z in (rest, cd, bf)); mx.eval(s.rest, s.cd, s.bf); hands, st = np.concatenate(hands), np.concatenate(st); order = np.argsort(gi, kind="stable"); C = 256; chunks = [order[i:i + C] for i in range(0, s.nb, C)]
        def read(g):         # groups sorted by board, so each chunk touches few boards
            y = np.stack([at(x) for x in g]); r = y["r"].astype(np.float32); r /= np.maximum(r.sum(-1, keepdims=True), 1e-9); u, j = np.unique(gi[g], return_inverse=True); return r, y["v"], y["spr"], u, j.reshape(-1), (rr.equity(ub[u]).astype(np.float16) if NB < 5 else None)
        o = dict(r=[], v=[], eq=[], m=[], spr=[])
        with cf.ThreadPoolExecutor(6) as ex:
            for r, v, sp, u, j, M in ex.map(read, chunks):
                x = mx.array(r); g = len(r); opp = mx.contiguous(x[:, :, ::-1].reshape(g, 2 * G, n)); h = mx.array(hands[u])[mx.array(j)]
                if M is None: e, m = fast.river(opp, h, mx.array(st[u])[mx.array(j)])
                else:
                    from gpu_solve import mass
                    m = mass(h, opp); e = mx.zeros(opp.shape); M = mx.array(M); e = ((opp * 256).astype(f16) @ M.swapaxes(1, 2)[mx.array(j)]).astype(mx.float32) / 256
                e = mx.where(m > 1e-5, e / mx.maximum(m, 1e-5), 0).reshape(x.shape).astype(f16); m = m.reshape(x.shape).astype(f16); v = mx.array(v.astype(np.float16)); nan = mx.isnan(v); v, m = mx.where(nan, 0, v), mx.where(nan, 0, m)   # invalid labels carry no weight
                z = (x * 256).astype(f16), v.astype(f16), e, m.astype(f16), mx.array(sp); mx.eval(z)
                for q, w in zip(("r", "v", "eq", "m", "spr"), z): o[q].append(w)
        for q in o: setattr(s, q, mx.concatenate(o[q])); mx.eval(getattr(s, q)); o[q] = None
        s.gi = mx.array(gi[order].astype(np.int32)); bs = gi[order]; s.val_b = max(20, min(1500, U // 12)); hold = np.random.default_rng(2).permutation(U)[: s.val_b]; inval = np.isin(bs, hold) if NB > 3 else np.random.default_rng(2).random(len(bs)) < 0.04    # whole boards are held out; there are only 1,755 flops, so there it is single groups
        s.vi, s.ti = np.where(inval)[0].astype(np.int32), np.where(~inval)[0].astype(np.int32); s.vi = np.random.default_rng(3).permutation(s.vi)[:2048]; s.boards = U
    def get(s, i): j = s.gi[i]; return s.cd[j], s.bf[j], s.rest[j].astype(HP), s.r[i].astype(mx.float32) / 256, s.eq[i].astype(mx.float32), s.m[i].astype(mx.float32), s.spr[i], s.v[i].astype(mx.float32), (None if s.M is None else s.M[j])
S = [Data(p, int(q)) for p, q in zip(a.data.split(","), (a.max.split(",") * 9))]; W = np.array([float(x) for x in a.mix.split(",")]) if a.mix else np.ones(len(S)); W /= W.sum(); load = time.time() - t0
print(f"{sum(s.n for s in S):,} situations on {sum(s.boards for s in S):,} boards ready in {load:.0f}s, {mx.get_active_memory() / 1e9:.1f} GB", flush=True)

m = net.Net(**{k: getattr(a, k) for k in ("d", "enc", "w", "blocks", "hist", "eqpool", "tie", "hand", "refine", "kn", "own", "act", "opts", "rounds")})
if a.init: m.load_weights(a.init)
mx.eval(m.parameters()); print("params", sum(x.size for _, x in tree_flatten(m.parameters())), flush=True)
def forward(p, x):
    cd, bf, rest, r, eq, cm, spr, v, M = x; m.update(tree_map(lambda z: z.astype(HP), p)); y = m(m.encode_parts(cd, bf.astype(HP), rest), bf, eq, cm, r, spr, E=None if not a.act else fast.river_faced(cd, rest[..., 14].astype(mx.float32)) if M is None else fast.dense_faced(cd, M.astype(f16) / 44 if NB == 4 else M)); m.update(p); return y
def parts(p, x):
    y = forward(p, x); r, cm, v = x[3], x[5], x[7]; ok = cm > 1e-3; e = (y - v) * ok; u = ok / mx.maximum(ok.sum(-1, keepdims=True), 1); w = r * ok; return e, u, w / mx.maximum(w.sum(-1, keepdims=True), 1e-9)
def loss(p, x): e, u, w = parts(p, x); ae = mx.abs(e); hb = mx.where(ae < a.delta, 0.5 * e * e / a.delta, ae - a.delta / 2); return (hb * ((1 - a.rw) * u + a.rw * w)).sum(-1).mean()
big = lambda k, x: x.ndim == 2 and min(x.shape) > 64 and not k.startswith(("out", "r2", "pin", "p1", "p2", "p3", "e1", "ok", "g1", "g2"))
o = opt.MultiOptimizer([opt.Muon(learning_rate=a.mlr, weight_decay=0.0), opt.AdamW(learning_rate=a.lr, weight_decay=a.wd)], [big]) if a.opt == "muon" else opt.AdamW(learning_rate=a.lr, weight_decay=a.wd)
def set_lr(k):
    if a.opt == "muon": o.optimizers[0].learning_rate = mx.array(a.mlr * k); o.optimizers[1].learning_rate = mx.array(a.lr * k)
    else: o.learning_rate = mx.array(a.lr * k)
P = tree_unflatten(tree_flatten(m.parameters())); o.init(P); ema = tree_map(lambda x: x + 0, P)
def make(s):
    def step(P, st, ema, i, d):
        o.state = st; l, g = mx.value_and_grad(loss)(P, s.get(i)); g, _ = opt.clip_grad_norm(g, 1.0); P = o.apply_gradients(g, P); return l, P, o.state, tree_map(lambda x, y: x * d + y * (1 - d), ema, P)
    return mx.compile(step)
F = [make(s) for s in S]; ev = mx.compile(lambda P, x: (lambda e, u, w: ((mx.abs(e) * u).sum(-1).mean(), (mx.abs(e) * w).sum(-1).mean()))(*parts(P, x)))
def validate(s, P): z = [ev(P, s.get(mx.array(s.vi[i:i + 128]))) for i in range(0, len(s.vi), 128)]; mx.eval(z); return [sum(q[k].item() for q in z) / len(z) for k in (0, 1)]
rng = np.random.default_rng(a.seed); st = o.state; t1 = last = time.time(); done = 0
for i in range(a.steps):
    k = rng.choice(len(S), p=W); s = S[k]; fr = i / a.steps; set_lr(min(1, (i + 1) / 100) * (0.5 * (1 + np.cos(np.pi * fr)) * 0.98 + 0.02)); st = o.state
    ix = mx.array(s.ti[rng.integers(0, len(s.ti), a.boards)]); l, P, st, ema = F[k](P, st, ema, ix, mx.array(min(0.998, i / (i + 30)))); o.state = st; mx.async_eval(l, P, st, ema)
    if i % 20 == 19: mx.eval(l, P, st, ema)
    if time.time() - last > 15: last = time.time(); print(f"{fr:4.0%} step {i} ({(i + 1) * a.boards * G / (last - t1):.0f}/s) val range " + " | ".join(f"{validate(q, ema)[1]:.4f}" for q in S), flush=True)
mx.eval(P, ema); tt = time.time() - t1; r = [validate(s, ema) for s in S]
tr = [ev(ema, S[0].get(mx.array(S[0].ti[np.random.default_rng(9).integers(0, len(S[0].ti), 128)]))) for i in range(10)]; mx.eval(tr); print(f"on boards it trained on: range {sum(z[1].item() for z in tr) / len(tr):.5f}")
if True:
    m.update(ema); m.save_weights(a.out + ".safetensors"); json.dump(m.cfg, open(a.out + ".json", "w"))
if not (a.refine or a.hand or a.kn): m.save_rr(a.out + ".rrn", dict(street=a.street))
print(f"RESULT uniform {r[0][0]:.5f} range " + " ".join(f"{x[1]:.5f}" for x in r) + f" steps {a.steps} in {tt:.0f}s ({a.steps * a.boards * G / tt:.0f} situations/s) plus {load:.0f}s loading")
