"""Solve self-play situations on the GPU and keep everything useful from each solution:
  OUT/root   the situation itself, solved                          -> trains the start-of-street net
  OUT/ends   every way the street can end (about a dozen), each labelled by averaging the next street's net over all next cards
                                                                    -> trains the end-of-street net
python harvest.py turn|flop SOLVER_NET NEXT_NET OUT STATES[,STATES] [--iters 240] [--max N]"""
import argparse, glob, os, queue, threading, time
import numpy as np, mlx.core as mx, rr
from gpu_solve import GpuSolver, load_net, Tree
from fast import Averager
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("street", "net", "next", "out", "states")]; ap.add_argument("--iters", type=int, default=240); ap.add_argument("--batch", type=int, default=192); ap.add_argument("--max", type=int, default=0); ap.add_argument("--keep", type=int, default=12); ap.add_argument("--q", type=int, default=0)
a = ap.parse_args(); NB = dict(turn=4, flop=3)[a.street]; n = rr.nhand(NB); dt = rr.Shards("/nonexistent", NB).dt; [os.makedirs(f"{a.out}/{d}", exist_ok=True) for d in ("root", "ends")]
D = np.concatenate([np.fromfile(f, dt) for p in a.states.split(",") for f in sorted(glob.glob(p))]); rng = np.random.default_rng(0)
if a.max and len(D) > a.max: g = rng.permutation(len(D) // 4)[: a.max // 4]; D = D.reshape(-1, 4)[g].reshape(-1)
N = len(D); order = np.argsort(D["spr"], kind="stable"); bs = [order[i:i + a.batch] for i in range(0, N, a.batch)]; rng.shuffle(bs); print(N, "situations", flush=True)
S = GpuSolver(load_net(a.net)); A = Averager(a.next); cache = {}; q = queue.Queue(4); Q = a.q or (6 if NB == 4 else 2)
def parts(b):
    if NB != 3: return rr.features(b), rr.equity(b)
    for x in b:
        if x.tobytes() not in cache: cache[x.tobytes()] = (rr.features(x[None])[0], rr.equity(x[None])[0].astype(np.float16))
    p = [cache[x.tobytes()] for x in b]; return np.stack([z[0] for z in p]), np.stack([z[1] for z in p]).astype(np.float32)
def work():
    for ix in bs: g = D[ix]; b = np.ascontiguousarray(g["b"][:, :NB]); q.put((ix, b, g["r"].astype(np.float32)[:, None], float(np.median(g["spr"])), *parts(b)))
threading.Thread(target=work, daemon=True).start(); prep = {}
def cpu(b):   # next-card preparation; flops repeat, so remember them
    if NB != 3: return A.cpu(b)
    k = b.tobytes(); prep[k] = prep.get(k) or A.cpu(b); return prep[k]
jobs = queue.Queue(8); ready = queue.Queue(8)
def prepper():
    while True:
        j = jobs.get(); ready.put(None if j is None else (*j, [cpu(j[0][i:i + Q]) for i in range(0, len(j[0]), Q)]))
        if j is None: return
threading.Thread(target=prepper, daemon=True).start(); made = 0; t0 = time.time(); buf = []; shard = 0
def label(j):
    global made, buf, shard
    b, r, spr, cs = j; G = r.shape[1]; v = []
    for k, c in enumerate(cs): x = mx.array(r[k * Q:(k + 1) * Q]); v.append(A(x, np.broadcast_to(spr, (len(x), G)).astype(np.float32), c)); mx.async_eval(v[-1])
    v = np.concatenate([np.array(x) for x in v]); rec = np.zeros(len(b) * G, dt); rec["b"][:, :NB] = np.repeat(b, G, 0); rec["spr"] = np.tile(spr, len(b)); r2 = r.reshape(-1, 2, n); rec["r"] = r2 / r2.max(-1, keepdims=True); rec["v"] = v.reshape(-1, 2, n); buf.append(rec); made += len(rec)
    if sum(map(len, buf)) >= 20000: np.concatenate(buf).tofile(f"{a.out}/ends/x_{shard:04d}.bin"); shard += 1; buf = []
done = 0; pending = 0
for k in range(len(bs)):
    ix, b, r, spr, f, M = q.get(); v, lr, t = S.solve(b, r, spr, iters=a.iters, every=1, f=f, M=M); D["v"][ix] = v[:, 0]; D["spr"][ix] = spr; done += len(ix)
    l = np.stack([np.array(x)[:, :, 0] for x in lr], 2); z = l.sum(-1); w = np.sqrt(z[..., 0] * z[..., 1]).mean(0); good = np.where((w > 2e-4) & (t.leaf_spr > 0.02))[0]; good = good[np.argsort(-w[good])][: a.keep]; good = good[: len(good) // 4 * 4]
    if len(good):
        x = l[:, good]; s_ = x.sum(-1, keepdims=True); ok = (s_ > 1e-9).all((1, 2, 3)); x = x[ok] / s_[ok]      # a board goes in only if every kept line is reachable on it
        if len(x): jobs.put((b[ok], x.astype(np.float32), t.leaf_spr[good].astype(np.float32))); pending += 1
    while not ready.empty(): label(ready.get()); pending -= 1
    if k % 20 == 0: print(f"{done:,} solved, {done / (time.time() - t0):.0f} a second; {made:,} street ends labelled", flush=True)
while pending: label(ready.get()); pending -= 1
if buf: np.concatenate(buf).tofile(f"{a.out}/ends/x_{shard:04d}.bin")
for s in range(0, N, 20000): D[s:s + 20000].tofile(f"{a.out}/root/x_{s // 20000:04d}.bin")
print(f"RESULT {done:,} solved and {made:,} street ends labelled in {time.time() - t0:.0f}s", flush=True)
