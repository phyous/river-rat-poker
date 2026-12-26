"""Value net: (board, both ranges, stack-to-pot) -> EV in pots for every hand of both players.

v(h) = all-in equity vs the opponent's range  +  what betting adds
The hand encoder runs once per board; per query only two matrix products and a small MLP remain.
"""
import json, struct
import mlx.core as mx, mlx.nn as nn
import numpy as np
from rr import F

SPR = [0.05, 0.15, 0.4, 1, 2.5, 6, 15, 40, 100]
POLY = 6

def spr_feats(s):  # [...]-> [..., len(SPR)+1]
    l = mx.log(mx.maximum(s, 0.01))[..., None]
    c = mx.array([np.log(x) for x in SPR], dtype=mx.float32)
    return mx.concatenate([mx.maximum(0, 1 - mx.abs(l - c) / 0.95), l / 5], -1)

def poly(e):
    return mx.stack([mx.ones_like(e), e, e * e, e * e * e, mx.maximum(0, e - 0.25), mx.maximum(0, -e - 0.25)], -1)

def poly_apply(e, q):   # sum_j coef_j * basis_j(e) without materialising the basis; q [...,POLY], e [...,n]
    c = [q[..., j:j + 1] for j in range(POLY)]
    return c[0] + e * (c[1] + e * (c[2] + e * c[3])) + c[4] * mx.maximum(0, e - 0.25) + c[5] * mx.maximum(0, -e - 0.25)

_hist = mx.fast.metal_kernel(name="rr_hist", input_names=["r", "e"], output_names=["out"], source="""
    uint row = thread_position_in_grid.x; uint n = r_shape[1];
    float acc[K]; for (int k = 0; k < K; k++) acc[k] = 0;
    for (uint i = 0; i < n; i++) {
        float w = r[row * n + i]; if (w == 0) continue;
        float y = clamp((e[row * n + i] + 1.0f) * 0.5f * (K - 1), 0.0f, float(K - 1));
        int b = min(int(y), K - 2); float f = y - b;
        acc[b] += w * (1 - f); acc[b + 1] += w * f;
    }
    for (int k = 0; k < K; k++) out[row * K + k] = acc[k];
""")
def hist(r, e, K):      # equity histogram of each range: r, e [...,n] -> [...,K]
    n = r.shape[-1]; m = r.size // n
    o = _hist(inputs=[mx.contiguous(r.reshape(m, n)), mx.contiguous(e.reshape(m, n))], template=[("K", K)], grid=(m, 1, 1), threadgroup=(min(m, 64), 1, 1), output_shapes=[(m, K)], output_dtypes=[mx.float32])[0]
    return mx.stop_gradient(o.reshape(*r.shape[:-1], K))

def curve(e, q):         # piecewise-linear function of e in [-1,1] with knots q [...,KN], evaluated for every hand: e [...,n]
    K = q.shape[-1]; y = mx.clip((e + 1) * 0.5 * (K - 1), 0, K - 1.001); b = mx.stop_gradient(mx.floor(y)).astype(mx.int32); f = y - b
    return mx.take_along_axis(q, b, -1) * (1 - f) + mx.take_along_axis(q, b + 1, -1) * f

# The two per-hand halves of `Net.mini`, for solving and labelling (no gradients needed). Rows come in pairs: row^1 is the other player at the same table.
_lines = mx.fast.metal_kernel(name="rr_lines", input_names=["l", "r", "eq", "kn", "val"], output_names=["y"], source="""
    uint h = thread_position_in_grid.x, w = thread_position_in_grid.y; uint n = eq_shape[1], W = kn_shape[2]; float z[J], top = -1e30f;
    float a = clamp((eq[w * n + h] + 1) * 7.5f, 0.0f, 14.999f), b = clamp((eq[(w ^ 1) * n + h] + 1) * 7.5f, 0.0f, 14.999f); int i = int(a), k = int(b); a -= i; b -= k;
    for (int j = 0; j < J; j++) {
        size_t q = (size_t(w) * J + j) * W; float x = float(l[(size_t(w) * J + j) * n + h]) + 4 * (float(kn[q + i]) * (1 - a) + float(kn[q + i + 1]) * a + float(kn[q + 16 + k]) * (1 - b) + float(kn[q + 17 + k]) * b);
        if (LATER) for (int o = 0; o < KO; o++) x += 4 * float(kn[q + 32 + o]) * val[(size_t(w) * KO + o) * n + h];
        z[j] = x; top = max(top, x);
    }
    float sum = 0; for (int j = 0; j < J; j++) { z[j] = exp(z[j] - top); sum += z[j]; }
    float u = r[w * n + h] / sum; for (int j = 0; j < J - 1; j++) y[(size_t(w ^ 1) * (J - 1) + j) * n + h] = u * z[j];
""")
_reply = mx.fast.metal_kernel(name="rr_reply", input_names=["a", "b", "eq", "m", "q", "be"], output_names=["o", "val"], source="""
    uint h = thread_position_in_grid.x, w = thread_position_in_grid.y; uint n = eq_shape[1]; const int F = 2 * J + 1; float mm = m[w * n + h], im = mm > 1e-5f ? 1 / mm : 0, has = mm > 1e-5f ? 1 : 0, f[F], v[KO], top = -1e30f, ra = eq[w * n + h] * has, rb = has;
    for (int j = 0; j < J - 1; j++) { size_t t = (size_t(w) * (J - 1) + j) * n + h; f[j] = a[t] * im; f[J + j] = b[t] * im; ra -= f[j]; rb -= f[J + j]; }
    f[J - 1] = ra; f[2 * J - 1] = rb; f[2 * J] = 1;
    for (int k = 0; k < KO; k++) { size_t t = (size_t(w) * KO + k) * F; float x = 0; for (int j = 0; j < F; j++) x += float(q[t + j]) * f[j]; v[k] = x; top = max(top, x); if (KEEP) val[(size_t(w) * KO + k) * n + h] = x; }
    float s = 0; for (int k = 0; k < KO; k++) s += exp((v[k] - top) * be[0]); o[w * n + h] = top + log(s) / be[0];
""")

class Net(nn.Module):
    fast = False
    def __init__(self, d=256, enc=256, w=768, blocks=3, hist=0, eqpool=0, res2=0, refine=0, hand=0, eq2=0, tie=0, kn=0, own=0, act=0, opts=4, rounds=1):
        super().__init__()
        self.cfg = dict(d=d, enc=enc, w=w, blocks=blocks, hist=hist, eqpool=eqpool, res2=res2, **{k: v for k, v in dict(refine=refine, hand=hand, eq2=eq2, tie=tie, kn=kn, own=own, act=act).items() if v}, **(dict(opts=opts, rounds=rounds) if act else {}))
        self.e1, self.e2 = nn.Linear(F, enc), nn.Linear(enc, enc)
        self.pin = nn.Linear(enc, d)
        if not tie: self.p1, self.p2 = nn.Linear(enc, d), nn.Linear(enc, d)   # tie: one embedding serves for reading ranges and writing values
        self.c0 = nn.Linear(2 * d * (1 + eqpool) + 2 * hist * (1 + bool(eq2)) + 52 + len(SPR) + 1, w)
        self.bl = [nn.Linear(w, w) for _ in range(blocks)]
        if res2: self.bl2 = [nn.Linear(w, w) for _ in range(blocks)]
        self.out = nn.Linear(w, 2 * (2 * d + POLY))
        self.out.weight = self.out.weight * 0.05
        # kn: value as a free curve of the hand's equity; own: and of its rank inside its own range (the same numbers, seen from the other seat)
        if kn: self.ok = nn.Linear(w, 2 * kn * (1 + own)); self.ok.weight = self.ok.weight * 0.05
        if act:      # a street in miniature: ranges split into `act` learned lines, exact equity and blockers against each, best of `opts` replies per hand
            self.g1 = [nn.Linear(w, 2 * act * (d + 32 + opts * (i > 0))) for i in range(rounds)]; self.g2 = [nn.Linear(w, 2 * opts * (2 * act + 1)) for i in range(rounds)]; self.beta = mx.array([3.0] * rounds)
            for i in range(rounds): self.g1[i].weight = self.g1[i].weight * 0.3; self.g2[i].weight = self.g2[i].weight * 0.1
        if refine:   # second look: pool the first answer over each range, then correct it
            self.r0 = nn.Linear(4 * d + w, w // 2); self.r1 = nn.Linear(w // 2, w // 2); self.r2 = nn.Linear(w // 2, 2 * (2 * d + POLY)); self.r2.weight = self.r2.weight * 0.05
        if hand:     # a small nonlinear read-out per hand, steered by the situation
            self.p3 = nn.Linear(enc, 64); self.hq = nn.Linear(w, 2 * 64 * hand); self.h1 = nn.Linear(hand + 2 + (1 if eq2 else 0), 32); self.h2 = nn.Linear(32, 1); self.h2.weight = self.h2.weight * 0.05

    def encode(self, x): return self.heads(self.e1(x))
    def encode_parts(self, cards, board, rest):
        """Same as encode, without building the wide input: cards [B,n,2] canonical, board [B,52], rest [B,n,F-104]."""
        w = self.e1.weight.T; return self.heads(w[:52][cards].sum(-2) + (board @ w[52:104])[:, None] + rest @ w[104:] + self.e1.bias)
    def heads(self, h):
        h = nn.relu(h); h = h + nn.relu(self.e2(h)); a = self.pin(h)
        return (a, a if self.cfg.get("tie") else self.p1(h), a if self.cfg.get("tie") else self.p2(h)) + ((self.p3(h),) if self.cfg.get("hand") else ())

    def mini(self, x, emb, eq, m, r, E):
        """A street in miniature. Each range splits into J learned lines; every hand meets exact equity and blockers against each line and takes its best of K replies.
        The last line is what remains of the whole range, so only J-1 equity products are needed."""
        d, J, K_ = self.cfg["d"], self.cfg["act"], self.cfg["opts"]; B, G, _, n = r.shape; up = lambda z: z.astype(mx.float32); wide = (B, G, 2, J, n); less = (B, G, 2, J - 1, n)
        if self.fast:
            R = B * G * 2; out = 0; val = mx.zeros((1, 1)); c = mx.contiguous; q_, m_, r_ = (c(z.reshape(R, n)) for z in (eq, m, r)); T = self.cfg["rounds"]
            for t in range(T):
                g = self.g1[t](x).reshape(B, G, 2, J, -1); l = (g[..., :d].reshape(B, -1, d) @ emb.swapaxes(1, 2)).reshape(R, J, n); be = up(nn.softplus(up(self.beta[t]))) * 5
                y = _lines(inputs=[c(l), r_, q_, c(g[..., d:].reshape(R, J, -1)), val], template=[("J", J), ("KO", K_), ("LATER", int(t > 0))], grid=(n, R, 1), threadgroup=(32, 4, 1), output_shapes=[(R, J - 1, n)], output_dtypes=[mx.float32])[0]
                a_, b_ = E(y.reshape(B, 2 * G * (J - 1), n)); keep = int(t + 1 < T)
                o, val = _reply(inputs=[c(a_.reshape(R, J - 1, n)), c(b_.reshape(R, J - 1, n)), q_, m_, c(self.g2[t](x).reshape(R, K_, 2 * J + 1)), be.reshape(1)], template=[("J", J), ("KO", K_), ("KEEP", keep)], grid=(n, R, 1), threadgroup=(32, 4, 1), output_shapes=[(R, n), (R, K_, n) if keep else (1, 1)], output_dtypes=[mx.float32] * 2)
                out = out + o.reshape(B, G, 2, n)
            return out
        im = mx.where(m > 1e-5, 1 / mx.maximum(m, 1e-5), 0)[:, :, :, None]; val = None; out = 0; ea, eb = (mx.broadcast_to(z[:, :, :, None], wide) for z in (eq, eq[:, :, ::-1])); has = (m > 1e-5).astype(mx.float32)[:, :, :, None]
        for t in range(self.cfg["rounds"]):       # from the second round on, who takes which line also depends on what each option was worth a round earlier
            g = self.g1[t](x).reshape(B, G, 2, J, -1); kn = up(g[..., d:]); l = up(g[..., :d].reshape(B, -1, d) @ emb.swapaxes(1, 2)).reshape(wide) + curve(ea, kn[..., :16]) * 4 + curve(eb, kn[..., 16:32]) * 4
            if t: l = l + (kn[..., 32:] @ val) * 4
            y = (r[:, :, :, None] * mx.softmax(l, 3))[:, :, ::-1, :-1]; a_, b_ = E(mx.contiguous(y.reshape(B, 2 * G * (J - 1), n))); a_, b_ = a_.reshape(less) * im, b_.reshape(less) * im
            f = mx.concatenate([a_, eq[:, :, :, None] * has - a_.sum(3, keepdims=True), b_, has - b_.sum(3, keepdims=True), mx.ones((B, G, 2, 1, n))], 3); q = up(self.g2[t](x)).reshape(B, G, 2, K_, 2 * J + 1); be = nn.softplus(self.beta[t]) * 5
            val = q @ f; out = out + mx.logsumexp(val * be, 3) / be
        return out

    def __call__(self, phi, bf, eq, m, r, spr, E=None):
        """phi: 3x[B,n,d]; bf [B,52]; r [B,G,2,n] sums to 1; eq,m [B,G,2,n]: equity (-1..1) and compatible mass
        of the opponent's range for each hand; spr [B,G]."""
        d = self.cfg["d"]; B, G, _, n = r.shape
        T_ = phi[0].dtype; up = lambda z: z.astype(mx.float32); sc = 256.0   # ranges are tiny numbers: scale them up in half precision
        pool = lambda z: up((z.reshape(B, 2 * G, n) * sc).astype(T_) @ phi[0]) / sc
        e = pool(r)                                               # [B,2G,d]
        x = [e.reshape(B, G, 2 * d)]
        if self.cfg["eqpool"]:   # where in the range the equity sits, in feature space
            x.append(pool(r * eq).reshape(B, G, 2 * d))
        K = self.cfg["hist"]
        if K:                    # each range's equity distribution: how polar, how capped
            x.append(hist(r, eq, K).reshape(B, G, 2 * K) * 4)
        e2 = None
        if self.cfg.get("eq2"):  # equity against the strong part of the opponent's range (their own equity as the weight)
            st = mx.maximum(eq, 0)[:, :, ::-1] * r[:, :, ::-1]; e2 = E(st)
            if K: x.append(hist(r, e2, K).reshape(B, G, 2 * K) * 4)
        x = mx.concatenate(x + [mx.broadcast_to(bf[:, None], (B, G, 52)), spr_feats(spr)], -1).astype(T_)
        x = nn.relu(self.c0(x))
        for i, l in enumerate(self.bl): x = x + (self.bl2[i](nn.relu(l(x))) if self.cfg["res2"] else nn.relu(l(x)))
        o = self.out(x).reshape(B, G * 2, -1)
        a = up(o[..., :d] @ phi[1].swapaxes(1, 2)).reshape(B, G, 2, n)
        b = up(o[..., d:2 * d] @ phi[2].swapaxes(1, 2)).reshape(B, G, 2, n)
        v = 0.5 * eq + a + eq * b + poly_apply(eq, up(o[..., 2 * d:]).reshape(B, G, 2, POLY))
        if self.cfg.get("kn"):
            q = up(self.ok(x)).reshape(B, G, 2, 1 + self.cfg.get("own", 0), self.cfg["kn"]); v = v + curve(eq, q[:, :, :, 0])
            if self.cfg.get("own"): v = v + curve(eq[:, :, ::-1], q[:, :, :, 1])
        if self.cfg.get("act"):
            v = v + self.mini(x, phi[0], eq, m, r, E)
        if self.cfg.get("hand"):
            q = self.hq(x).reshape(B, G * 2, 64, -1); H_ = q.shape[-1]
            u = (phi[3] @ q.transpose(0, 2, 1, 3).reshape(B, 64, -1)).reshape(B, n, G, 2, H_).transpose(0, 2, 3, 1, 4)
            f = [u, eq[..., None], v[..., None]] + ([e2[..., None]] if e2 is not None else [])
            v = v + up(self.h2(nn.relu(self.h1(mx.concatenate([z.astype(T_) for z in f], -1))))[..., 0])
        if self.cfg.get("refine"):
            t = v - 0.5 * eq; pv = pool(r * v).astype(T_); pt = pool(r * mx.abs(t)).astype(T_)
            y = nn.relu(self.r0(mx.concatenate([pv.reshape(B, G, 2 * d), pt.reshape(B, G, 2 * d), x], -1))); y = y + nn.relu(self.r1(y)); o = self.r2(y).reshape(B, G * 2, -1)
            v = v + up(o[..., :d] @ phi[1].swapaxes(1, 2)).reshape(B, G, 2, n) + v * up(o[..., d:2 * d] @ phi[2].swapaxes(1, 2)).reshape(B, G, 2, n) + poly_apply(v, up(o[..., 2 * d:]).reshape(B, G, 2, POLY))
        # zero-sum: both players' values, weighted by how often they hold each hand, cancel
        w = r * m
        z = w.sum((-1, -2), keepdims=True)
        return v - (v * w).sum((-1, -2), keepdims=True) / mx.maximum(z, 1e-9)

    def save_rr(self, path, meta=None):
        """Flat file for the Rust engine: magic, json header, then float32 tensors in header order."""
        t = []
        for name in ["e1", "e2", "pin"] + ([] if self.cfg.get("tie") else ["p1", "p2"]) + ["c0"] + [f"bl.{i}" for i in range(self.cfg["blocks"])] + ([f"b2.{i}" for i in range(self.cfg["blocks"])] if self.cfg["res2"] else []) + ["out"] + ([f"g{k}.{i}" for i in range(self.cfg["rounds"]) for k in (1, 2)] if self.cfg.get("act") else []):
            l = getattr(self, name[:2])[int(name[3:])] if name[0] == "g" else self.bl[int(name[3:])] if name.startswith("bl") else self.bl2[int(name[3:])] if name.startswith("b2") else getattr(self, name)
            t += [(name + ".w", np.array(l.weight.astype(mx.float32))), (name + ".b", np.array(l.bias.astype(mx.float32)))]
        if self.cfg.get("act"): t.append(("beta", np.array(self.beta.astype(mx.float32))))
        h = json.dumps(dict(cfg=self.cfg, meta=meta or {}, tensors=[[k, list(v.shape)] for k, v in t])).encode()
        with open(path, "wb") as f:
            f.write(b"RRN1" + struct.pack("<I", len(h)) + h)
            for _, v in t: f.write(v.astype("<f4").tobytes())

def load(path):
    """A trained net with its shape, from PATH.safetensors plus PATH.json (or the header of PATH.rrn)."""
    import os
    if os.path.exists(path + ".json"): cfg = json.load(open(path + ".json"))
    else: raw = open(path + ".rrn", "rb").read(); cfg = json.loads(raw[8:8 + struct.unpack("<I", raw[4:8])[0]])["cfg"]
    T = Net(**cfg); T.load_weights(path + ".safetensors"); return T

def two_hot(h):  # hands [B,n,2] uint8 -> [B,n,52]
    return (h[..., :1] == mx.arange(52)).astype(mx.float32) + (h[..., 1:] == mx.arange(52)).astype(mx.float32)

def compat_mass(H, r):  # mass of r (B,K,n) compatible with each hand
    cs = r @ H                                   # per-card mass
    return r.sum(-1, keepdims=True) - cs @ H.swapaxes(1, 2) + r

def river_eq(rank, H, r):
    """rank [B,n] showdown strength; r [B,K,n] -> win-lose mass, exactly, by dense comparison."""
    s = mx.sign(rank[:, :, None] - rank[:, None, :])
    s = s * ((H @ H.swapaxes(1, 2)) == 0)
    return r @ s.swapaxes(1, 2)

def prep(H, r_raw, rank=None, M=None, want_E=False):
    """r_raw [B,G,2,n] -> normalised ranges, eq (win-lose per compatible mass), compatible mass."""
    B, G, _, n = r_raw.shape
    r = r_raw / mx.maximum(r_raw.sum(-1, keepdims=True), 1e-9)
    opp = r[:, :, ::-1].reshape(B, 2 * G, n)
    m = mx.maximum(compat_mass(H, opp), 0)
    q = river_eq(rank, H, opp) if M is None else opp @ M.swapaxes(1, 2)
    if want_E:
        def E(w):    # equity per compatible mass against re-weighted ranges w [B,G,2,n] (already facing each player)
            w = w.reshape(B, 2 * G, n); mm = mx.maximum(compat_mass(H, w), 0); z = river_eq(rank, H, w) if M is None else w @ M.swapaxes(1, 2)
            return mx.where(mm > 1e-5, z / mx.maximum(mm, 1e-5), 0).reshape(r.shape)
        return r, mx.where(m > 1e-5, q / mx.maximum(m, 1e-5), 0).reshape(r.shape), m.reshape(r.shape), E
    return r, mx.where(m > 1e-5, q / mx.maximum(m, 1e-5), 0).reshape(r.shape), m.reshape(r.shape)
