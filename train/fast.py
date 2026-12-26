"""GPU building blocks shared by the data makers: exact river showdowns by sorting, and next-card averaging for many boards at once."""
import mlx.core as mx, numpy as np
import rr, net
f16 = mx.float16
# One thread per range: sweep hands from weakest to strongest once, tracking weight per card, so blockers are exact.
_src = """
    uint k = thread_position_in_grid.x, b = thread_position_in_grid.y, K = r_shape[1], n = r_shape[2]; size_t at = (size_t(b) * K + k) * n, bt = size_t(b) * n;
    float cs[52]; for (int i = 0; i < 52; i++) cs[i] = 0; float t = 0;
    for (uint a = 0; a < n;) {
        uint z = a; int g = grp[bt + a]; while (z < n && grp[bt + z] == g) z++;
        for (uint q = a; q < z; q++) { uint i = ord[bt + q]; e[at + i] = t - cs[c[(bt + i) * 2]] - cs[c[(bt + i) * 2 + 1]]; }
        for (uint q = a; q < z; q++) { uint i = ord[bt + q]; float x = r[at + i]; t += x; cs[c[(bt + i) * 2]] += x; cs[c[(bt + i) * 2 + 1]] += x; }
        for (uint q = a; q < z; q++) { uint i = ord[bt + q]; e[at + i] += t - cs[c[(bt + i) * 2]] - cs[c[(bt + i) * 2 + 1]]; }
        a = z;
    }
    for (uint i = 0; i < n; i++) { float x = t - cs[c[(bt + i) * 2]] - cs[c[(bt + i) * 2 + 1]]; e[at + i] -= x; m[at + i] = max(x + r[at + i], 0.0f); }
"""
_river = mx.fast.metal_kernel(name="rr_river", input_names=["r", "c", "ord", "grp"], output_names=["e", "m"], source=_src)
_river_raw = mx.fast.metal_kernel(name="rr_river_raw", input_names=["r", "c", "ord", "grp"], output_names=["e", "m"], source=_src.replace("max(x + r[at + i], 0.0f)", "x + r[at + i]"))
def river(r, c, strength):   # r [B,K,n]; c [B,n,2]; strength [B,n] -> (win-lose mass, compatible mass)
    o = mx.argsort(strength, axis=-1); s = mx.take_along_axis(strength, o, -1); g = mx.concatenate([mx.zeros((s.shape[0], 1), mx.int32), mx.cumsum((s[:, 1:] != s[:, :-1]).astype(mx.int32), -1)], -1)
    B, K, n = r.shape; return _river(inputs=[r, c, o.astype(mx.int32), g], grid=(K, B, 1), threadgroup=(min(K, 32), 1, 1), output_shapes=[r.shape, r.shape], output_dtypes=[mx.float32] * 2)

def river_faced(c, strength):
    """Differentiable: ranges [B,K,n] -> (win-lose mass, compatible mass) faced by every hand. Winning is antisymmetric and blocking symmetric, so the
    backward pass is the same sweep again."""
    o = mx.argsort(strength, axis=-1).astype(mx.int32); s = mx.take_along_axis(strength, o, -1); g = mx.concatenate([mx.zeros((s.shape[0], 1), mx.int32), mx.cumsum((s[:, 1:] != s[:, :-1]).astype(mx.int32), -1)], -1); B, n = strength.shape
    def sweep(r): K = r.shape[1]; return _river_raw(inputs=[r, c, o, g], grid=(K, B, 1), threadgroup=(min(K, 32), 1, 1), output_shapes=[r.shape, r.shape], output_dtypes=[mx.float32] * 2)
    @mx.custom_function
    def f(r): return tuple(sweep(r))
    @f.vjp
    def f_vjp(primals, cot, out): a, b = sweep(mx.contiguous(cot[0])), sweep(mx.contiguous(cot[1])); return b[1] - a[0]
    return f

_mass_raw = mx.fast.metal_kernel(name="rr_mass_raw", input_names=["r", "c"], output_names=["m"], source="""
    uint k = thread_position_in_grid.x, b = thread_position_in_grid.y, K = r_shape[1], n = r_shape[2];
    size_t at = (size_t(b) * K + k) * n, ct = size_t(b) * n * 2; float cs[52]; for (int i = 0; i < 52; i++) cs[i] = 0; float t = 0;
    for (uint i = 0; i < n; i++) { float x = r[at + i]; t += x; cs[c[ct + 2 * i]] += x; cs[c[ct + 2 * i + 1]] += x; }
    for (uint i = 0; i < n; i++) m[at + i] = t - cs[c[ct + 2 * i]] - cs[c[ct + 2 * i + 1]] + r[at + i];
""")
def dense_faced(c, M):
    """The same before the river: M [B,n,n] half precision, all-in equity of row against column (antisymmetric)."""
    def mass(r): B, K, n = r.shape; return _mass_raw(inputs=[r, c], grid=(K, B, 1), threadgroup=(min(K, 32), 1, 1), output_shapes=[r.shape], output_dtypes=[mx.float32])[0]
    eq = lambda r: -((r * 256).astype(f16) @ M).astype(mx.float32) / 256
    @mx.custom_function
    def f(r): return eq(r), mass(mx.contiguous(r))
    @f.vjp
    def f_vjp(primals, cot, out): z = mx.maximum(mx.abs(cot[0]).sum(-1, keepdims=True), 1e-20); return mass(mx.contiguous(cot[1])) - eq(cot[0] / z) * z
    return f

def cards_of(f): return np.argsort(-f[:, :, :52], -1, kind="stable")[:, :, :2].astype(np.uint8)   # canonical-suit cards from the wide features

class Averager:
    """Values at the end of a street = the next street's net averaged over every next card. Works on Q boards x G situations at once."""
    def __init__(s, path): s.T = net.load(path); s.T.fast = True; s.T.update(__import__("mlx.utils", fromlist=["x"]).tree_map(lambda x: x.astype(f16), s.T.parameters())); mx.eval(s.T.parameters()); s.fn = mx.compile(s._run)
    def cpu(s, b):           # b [Q,nb]: everything the CPU prepares
        Q, nb = b.shape; n, n2, K = rr.nhand(nb), rr.nhand(nb + 1), 52 - nb; h1 = rr.hands(b).astype(np.int32); nx = []
        for q in b: d = np.array([c for c in range(52) if c not in q], np.uint8); nx.append(np.concatenate([np.repeat(q[None], K, 0), d[:, None]], 1))
        nx = np.concatenate(nx); h2 = rr.hands(nx).astype(np.int32); f = rr.features(nx); code = np.zeros((Q, 2704), np.int32); np.put_along_axis(code, h1[..., 0] * 52 + h1[..., 1], np.broadcast_to(np.arange(n, dtype=np.int32), (Q, n)), 1)
        fwd = np.take_along_axis(np.repeat(code, K, 0), h2[..., 0] * 52 + h2[..., 1], 1); inv = np.full((Q * K, n), n2, np.int32); np.put_along_axis(inv, fwd, np.broadcast_to(np.arange(n2, dtype=np.int32), fwd.shape), 1)
        return dict(h1=h1.astype(np.uint8), h2=h2.astype(np.uint8), cd=cards_of(f), bf=f[:, 0, 52:104], rest=f[:, :, 104:].astype(np.float16), st=f[:, :, 118], fwd=fwd, inv=inv, M=rr.equity(nx).astype(np.float16) if nb + 1 < 5 else None)
    def _run(s, r, spr, h1, h2, cd, bf, rest, st, fwd, inv, M, X=None, S=None):
        from gpu_solve import mass
        Q, G, _, n = r.shape; QK, n2 = h2.shape[:2]; K = QK // Q; R = mx.repeat(r.reshape(Q, 2 * G, n), K, 0); raw = mx.take_along_axis(R, mx.broadcast_to(fwd[:, None], (QK, 2 * G, n2)), -1).reshape(QK, G, 2, n2)
        z = mx.maximum(raw.sum(-1, keepdims=True), 1e-12); x = raw / z; opp = x[:, :, ::-1].reshape(QK, 2 * G, n2)
        if M is None: e, m = river(mx.contiguous(opp), h2, st)
        else: m = mass(h2, mx.contiguous(opp)); e = ((opp * 256).astype(f16) @ M.swapaxes(1, 2)).astype(mx.float32) / 256
        eq = mx.where(m > 1e-5, e / mx.maximum(m, 1e-5), 0).reshape(x.shape); m = m.reshape(x.shape)
        E = None if not s.T.cfg.get("act") else river_faced(h2, st) if M is None else dense_faced(h2, M)
        v = s.T(s.T.encode_parts(cd, bf.astype(f16), rest), bf, eq, m, x, mx.repeat(spr, K, 0), E=E) * m * z[:, :, ::-1]
        back = lambda y: mx.take_along_axis(mx.concatenate([y, mx.zeros((QK, G, 2, 1))], -1), mx.broadcast_to(inv[:, None, None], (QK, G, 2, n)), -1).reshape(Q, K, G, 2, n)
        tot = back(v).sum(1)
        if X is not None:    # X: exact values on a random few of the next cards (S marks them). Their average error stands in for the net's error everywhere: unbiased, at a fraction of the solves
            on = S[:, None, None, None].astype(mx.float32); d = back((X * m * z[:, :, ::-1] - v) * on).sum(1); seen = ((inv < n2) * S[:, None]).reshape(Q, K, n).sum(1).astype(mx.float32)[:, None, None]; tot = tot + d * (K - 2) / mx.maximum(seen, 1) * (seen > 0)
        v = tot / (K - 4)
        w = mass(h1, mx.contiguous(r[:, :, ::-1].reshape(Q, 2 * G, n))).reshape(Q, G, 2, n); return mx.where(w > 1e-5, v / mx.maximum(w, 1e-5), 0)
    def __call__(s, r, spr, c, X=None, S=None):   # r [Q,G,2,n] sums to 1; X [Q*K,G,2,n2], S [Q*K]: exact values on some next cards
        a = [mx.array(c[k]) for k in ("h1", "h2", "cd", "bf", "rest", "st", "fwd", "inv")], None if c["M"] is None else mx.array(c["M"])
        return s.fn(r, mx.array(spr), *a[0], a[1]) if X is None else s.fn(r, mx.array(spr), *a[0], a[1], mx.array(X), mx.array(S))
