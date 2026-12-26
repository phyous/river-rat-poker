"""Re-solve self-play situations on the GPU with the newest nets.
python gpu_resolve.py turn|flop NET OUTDIR STATES[,STATES...] [--iters 240]
Situations are sorted by stack-to-pot ratio, so each batch can share one tree (ratios within a batch differ by a fraction of a percent)."""
import argparse, glob, os, queue, threading, time
import numpy as np, rr
from gpu_solve import GpuSolver, load_net
ap = argparse.ArgumentParser(); ap.add_argument("street"); ap.add_argument("net"); ap.add_argument("out"); ap.add_argument("states"); ap.add_argument("--iters", type=int, default=240); ap.add_argument("--batch", type=int, default=192)
a = ap.parse_args(); NB = dict(turn=4, flop=3)[a.street]; n = rr.nhand(NB); dt = rr.Shards("/nonexistent", NB).dt; os.makedirs(a.out, exist_ok=True)
D = np.concatenate([np.fromfile(f, dt) for p in a.states.split(",") for f in sorted(glob.glob(p))]); N = len(D); order = np.argsort(D["spr"], kind="stable"); print(N, "situations", flush=True)
S = GpuSolver(load_net(a.net)); cache = {}; q = queue.Queue(6); bs = [order[i:i + a.batch] for i in range(0, N, a.batch)]
np.random.default_rng(0).shuffle(bs)   # so progress estimates are fair and a partial run covers every depth
def parts(b):
    if NB != 3: return rr.features(b), rr.equity(b)
    for x in b:
        if x.tobytes() not in cache: cache[x.tobytes()] = (rr.features(x[None])[0], rr.equity(x[None])[0].astype(np.float16))
    p = [cache[x.tobytes()] for x in b]; return np.stack([z[0] for z in p]), np.stack([z[1] for z in p]).astype(np.float32)
def work():
    for ix in bs:
        g = D[ix]; b = np.ascontiguousarray(g["b"][:, :NB]); r = g["r"].astype(np.float32); q.put((ix, b, r[:, None], float(np.median(g["spr"])), *parts(b)))
threading.Thread(target=work, daemon=True).start(); t0 = time.time(); done = 0
for k in range(len(bs)):
    ix, b, r, spr, f, M = q.get(); v, _, _ = S.solve(b, r, spr, iters=a.iters, every=1, f=f, M=M); D["v"][ix] = v[:, 0]; D["spr"][ix] = spr; done += len(ix)
    if k % 20 == 0: print(f"{done:,} solved, {done / (time.time() - t0):.0f} a second", flush=True)
for s in range(0, N, 20000): D[s:s + 20000].tofile(f"{a.out}/x_{s // 20000:04d}.bin")
