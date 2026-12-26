"""Grade nets on the gold set: 800 held-out self-play turn endings with all 48 rivers solved to convergence.
python gold.py [--mix] NET [...]     street "turn" nets are graded directly, river nets through averaging over every river.  --mix also grades the average of all."""
import sys, glob, json, numpy as np, mlx.core as mx, rr, net, fast
from gpu_solve import mass
dt = rr.Shards("/x", 4).dt; D = np.concatenate([np.fromfile(f, dt) for f in sorted(glob.glob("../work/gold/turn_end/*.bin"))]); N = len(D); B = np.ascontiguousarray(D["b"][::4, :4])
r = D["r"].astype(np.float32); r /= np.maximum(r.sum(-1, keepdims=True), 1e-9); V = D["v"].astype(np.float32); sp = D["spr"].astype(np.float32)
def student(T):
    o = []
    for i in range(0, N // 4, 25):
        b = B[i:i + 25]; f = rr.features(b); R = mx.array(r[i * 4:(i + 25) * 4].reshape(len(b), 4, 2, -1)); h = mx.array(rr.hands(b)); M = mx.array(rr.equity(b)); x = mx.contiguous(R[:, :, ::-1].reshape(len(b), 8, -1)); m = mass(h, x); e = x @ M.swapaxes(1, 2)
        e = mx.where(m > 1e-5, e / mx.maximum(m, 1e-5), 0).reshape(R.shape); m = m.reshape(R.shape); bf = mx.array(f[:, 0, 52:104])
        o.append(np.array(T(T.encode_parts(mx.array(fast.cards_of(f)), bf, mx.array(f[:, :, 104:])) if hasattr(T, "encode_parts") else T.encode(mx.array(f)), bf, e, m, R, mx.array(sp[i * 4:(i + 25) * 4].reshape(-1, 4)), E=fast.dense_faced(h, M) if T.cfg.get("act") else None)).reshape(-1, 2, 1128))
    return np.concatenate(o)
def teacher(p):
    A = fast.Averager(p); return np.concatenate([np.array(A(mx.array(r[i * 4:(i + 10) * 4].reshape(-1, 4, 2, 1128)), sp[i * 4:(i + 10) * 4].reshape(-1, 4), A.cpu(B[i:i + 10]))).reshape(-1, 2, 1128) for i in range(0, N // 4, 10)])
def street(p):
    try: raw = open(p + ".rrn", "rb").read(4096); return "turn" if b'"turn"' in raw else "river"
    except FileNotFoundError: return "river"
err = lambda y: float((np.abs(y - V) * r).sum(-1).mean()); bias = lambda y: float(np.abs(((y - V) * r).sum(-1)).mean()); P = []
if __name__ == "__main__":
    for p in [a for a in sys.argv[1:] if a[0] != "-"]:
        s = street(p); y = student(net.load(p)) if s == "turn" else teacher(p); P.append(y); print(f"{p:28} {s:6} error {err(y):.5f}   whole-range value off by {bias(y):.5f}   error over all hands {np.abs(y - V).mean():.5f}", flush=True)
    if "--mix" in sys.argv: print(f"{'average of all':35} error {err(np.mean(P, 0)):.5f}")
