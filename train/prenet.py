"""End-of-preflop net on the 169 starting-hand classes.
Target: the flop net averaged over all 22,100 flops (1,755 up to suits), exactly.
python prenet.py FLOP_TEACHER OUT --samples N --minutes M"""
import argparse, itertools, json, struct, time
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as opt, numpy as np
from mlx.utils import tree_flatten, tree_map
import rr, net, fast
ap = argparse.ArgumentParser(); ap.add_argument("teacher"); ap.add_argument("out"); ap.add_argument("--samples", type=int, default=100000)
ap.add_argument("--minutes", type=float, default=10); ap.add_argument("--w", type=int, default=512); ap.add_argument("--cache", default=""); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--states")
a = ap.parse_args()

def iso_flops():
    seen = {}
    for f in itertools.combinations(range(52), 3):
        k = min(tuple(sorted((c & ~3) | p[c & 3] for c in f)) for p in itertools.permutations(range(4)))
        seen[k] = seen.get(k, 0) + 1
    return np.array(list(seen), np.uint8), np.array(list(seen.values()), np.float32)
flops, mult = iso_flops(); assert len(flops) == 1755 and mult.sum() == 22100
C = rr.hands(np.zeros((1, 0), np.uint8))[0].astype(int) if False else np.array([(lo, hi) for hi in range(52) for lo in range(hi)])
hi, lo = C[:, 1] >> 2, C[:, 0] >> 2; cls = np.where((C[:, 0] & 3) == (C[:, 1] & 3), hi * 13 + lo, lo * 13 + hi)   # same as class_of in Rust
size = np.bincount(cls, minlength=169).astype(np.float32); code = np.zeros((52, 52), int); code[C[:, 0], C[:, 1]] = np.arange(1326)
P = np.zeros((1326, 169), np.float32); P[np.arange(1326), cls] = 1
H = np.zeros((1326, 52), np.float32); H[np.arange(1326), C[:, 0]] = 1; H[np.arange(1326), C[:, 1]] = 1
compat = ((H @ H.T) == 0).astype(np.float32); mass = (P.T @ compat @ P) / np.outer(size, size)

T = net.load(a.teacher)
CH = 13; chunks = []; eqc = np.zeros((169, 169), np.float64); t0 = time.time()
for i in range(0, 1755, CH):
    b = flops[i:i + CH]; f = rr.features(b); h = rr.hands(b).astype(int); M = rr.equity(b); ix = code[h[..., 0], h[..., 1]]; cl = cls[ix]
    for j in range(len(b)):
        p = P[ix[j]]; eqc += mult[i + j] * (p.T @ (M[j] @ p))
    phi = [x.astype(mx.float16) for x in T.encode(mx.array(f))]
    chunks.append((tuple(phi), mx.array(f[:, 0, 52:104]), mx.array(M).astype(mx.float16), mx.array(h.astype(np.uint8)), mx.array(cl.astype(np.int32)), mx.array(mult[i:i + CH]), mx.array(P[ix])))
    mx.eval(chunks[-1])
eqc = (eqc / 17296 / np.outer(size, size)).astype(np.float32)
aa, kk = 12 * 13 + 12, 11 * 13 + 11
print(f"flops cached {time.time()-t0:.0f}s; AA vs KK equity {0.5 + 0.5 * eqc[aa, kk] / mass[aa, kk]:.4f} (known 0.8195 incl. ties/2)", flush=True)
mS, mM, mE = mx.array(size), mx.array(mass), mx.array(eqc)

@mx.compile
def chunk_val(phi, bf, M, h, cl, mu, Pc, cr, spr):
    B, n = cl.shape; G = cr.shape[0]
    r = mx.take(cr / mS, cl.reshape(-1), axis=-1).reshape(G, 2, B, n).transpose(2, 0, 1, 3)
    rn, eq, cm = net.prep(net.two_hot(h), r, M=M.astype(mx.float32))
    v = T(tuple(x.astype(mx.float32) for x in phi), bf, eq, cm, rn, mx.broadcast_to(spr[None], (B, G)), E=fast.dense_faced(h, M) if T.cfg.get("act") else None) * cm * r.sum(-1, keepdims=True)[:, :, ::-1]
    return ((v.reshape(B, 2 * G, n) @ Pc) * mu[:, None, None]).sum(0).reshape(G, 2, 169)

def target(cr, spr):
    t = 0
    for phi, bf, M, h, cl, mu, Pc in chunks: t = t + chunk_val(phi, bf, M, h, cl, mu, Pc, cr, spr); mx.eval(t)
    cfv = t / mS / 17296
    return cfv / mx.maximum(cr[:, ::-1] @ mM, 1e-6)      # mass is symmetric

if a.cache and __import__("os").path.exists(a.cache): z = np.load(a.cache); X, Sp, Y = z["X"], z["S"], z["Y"]
else:
    X, Sp, Y = [], [], []; G = 256; t0 = time.time()
    Z = rr.Shards(a.states or "/nonexistent", 0, 4); srng = np.random.default_rng(a.seed)
    for k in range(-(-a.samples // G)):
        r, spr = rr.ranges(np.zeros((1, 0), np.uint8).reshape(1, 0), G, a.seed * 100003 + k)
        if len(Z.idx) and k % 2:   # every other batch: preflop endings from self-play
            _, sp, rs, _ = Z.batch(srng, G // 4); rs = rs.reshape(1, G, 2, 1326); r, spr = rs / rs.sum(-1, keepdims=True), sp.reshape(1, G)
        cr = (r[0] @ P).astype(np.float32); y = np.array(target(mx.array(cr), mx.array(spr[0]))); X.append(cr); Sp.append(spr[0]); Y.append(y)
        if k % 20 == 0: print("targets", (k + 1) * G, f"{(k + 1) * G / (time.time() - t0):.0f}/s", flush=True)
    X, Sp, Y = map(np.concatenate, (X, Sp, Y))
    if a.cache: np.savez(a.cache, X=X, S=Sp, Y=Y)

class Pre(nn.Module):
    def __init__(s, w): super().__init__(); d = [4 * 169 + len(net.SPR) + 1, w, w, w, w, 338]; s.l = [nn.Linear(i, o) for i, o in zip(d, d[1:])]; s.l[-1].weight = s.l[-1].weight * 0.05
    def __call__(s, cr, spr):
        opp = cr[:, ::-1]; m = opp @ mM; e = (opp @ mE.T) / mx.maximum(m, 1e-6)
        x = mx.concatenate([cr.reshape(-1, 338) * 8, e.reshape(-1, 338), net.spr_feats(spr)], -1)
        for i, l in enumerate(s.l):
            y = l(x)
            if i < len(s.l) - 1: y = nn.relu(y); y = y + x if y.shape == x.shape else y
            x = y
        v = x.reshape(-1, 2, 169) + 0.5 * e; w = cr * m
        return v - (v * w).sum((1, 2), keepdims=True) / w.sum((1, 2), keepdims=True)
mx.random.seed(0); m = Pre(a.w); nv = max(1000, len(X) // 50); o = opt.AdamW(1e-3, weight_decay=0.01); ema = tree_map(lambda x: x, m.parameters())
def loss(m, c, s, y): e = m(c, s) - y; ae = mx.abs(e); hb = mx.where(ae < .03, e * e / .06, ae - .015); w = 0.5 * c + 0.5 * mS / 1326; return (hb * w).sum(-1).mean()
st = [m.state, o.state]
def _s(c, s, y): l, g = nn.value_and_grad(m, loss)(m, c, s, y); o.update(m, g); return l
step = mx.compile(_s, inputs=st, outputs=st); Xt, St, Yt = mx.array(X[nv:]), mx.array(Sp[nv:]), mx.array(Y[nv:]); t0 = time.time(); i = 0; last = t0
def val(): k = m.parameters(); m.update(ema); e = mx.abs(m(mx.array(X[:nv]), mx.array(Sp[:nv])) - mx.array(Y[:nv])); m.update(k); return (e * mx.array(X[:nv])).sum(-1).mean().item()
while (fr := (time.time() - t0) / 60 / a.minutes) < 1:
    o.learning_rate = 1e-3 * min(1, (i + 1) / 500) * (0.5 * (1 + np.cos(np.pi * fr)) + 0.01); j = mx.random.randint(0, len(Xt), (512,))
    step(Xt[j], St[j], Yt[j]); ema = tree_map(lambda x, y: x * .999 + y * .001, ema, m.parameters()) if i > 1000 else tree_map(lambda x: x, m.parameters()); mx.eval(st, ema); i += 1
    if time.time() - last > 60: last = time.time(); print(f"{fr:.0%} step {i} val {val():.5f}", flush=True)
v = val(); m.update(ema); print(f"RESULT range {v:.5f} samples {len(X)}", flush=True)
t = [(f"l{i}.{k}", np.array(getattr(l, n))) for i, l in enumerate(m.l) for k, n in (("w", "weight"), ("b", "bias"))] + [("eq", eqc), ("mass", mass)]
h = json.dumps(dict(cfg=dict(layers=len(m.l)), tensors=[[k, list(x.shape)] for k, x in t])).encode()
open(a.out + ".rrn", "wb").write(b"RRN1" + struct.pack("<I", len(h)) + h + b"".join(x.astype("<f4").tobytes() for _, x in t))
