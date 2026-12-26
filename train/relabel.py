"""Give stored street ends fresh labels from a better next-street net. No solving: about a thousand times cheaper than making new ones.
python relabel.py turn|flop NEXT_NET OUT STATES[,STATES] [--max N]"""
import argparse, collections, glob, os, queue, threading, time
import numpy as np, mlx.core as mx, rr
from fast import Averager
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("street", "next", "out", "states")]; ap.add_argument("--max", type=int, default=0); ap.add_argument("--load", type=int, default=96, help="situations in flight at once"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); NB = dict(turn=4, flop=3)[a.street]; n = rr.nhand(NB); dt = rr.Shards("/nonexistent", NB).dt; os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(a.seed); LOAD = a.load if NB == 4 else a.load // 2
runs = collections.defaultdict(list); total = 0; files = [f for p in a.states.split(",") for f in sorted(glob.glob(p))]; rng.shuffle(files); D = []
for f in files:                    # neighbours on the same board are priced together
    x = np.memmap(f, dt, "r"); x = x[: len(x) // 4 * 4]; b = np.array(x["b"][::4, :NB]).astype(np.int64); D.append(x); cut = np.where((b[1:] != b[:-1]).any(1))[0] + 1; s = np.concatenate([[0], cut]); e = np.concatenate([cut, [len(b)]])
    for i, j in zip(s, e):
        while i < j: k = min(j - i, LOAD // 4); k = 1 << int(np.log2(k)); runs[k * 4].append((len(D) - 1, i * 4)); i += k; total += k * 4
    if a.max and total >= a.max: break
jobs = []
for L, z in runs.items(): Q = max(1, LOAD // L); rng.shuffle(z); jobs += [(L, z[i:i + Q]) for i in range(0, len(z) // Q * Q, Q)]
rng.shuffle(jobs); print(f"{total:,} situations, {len(jobs):,} batches", flush=True); A = Averager(a.next); q = queue.Queue(12); todo = iter(jobs); lock = threading.Lock(); NT = 5
def work():
    while True:
        with lock: j = next(todo, None)
        if j is None: q.put(None); return
        x = np.stack([np.array(D[f][i:i + j[0]]) for f, i in j[1]]); r = x["r"].astype(np.float32); r /= np.maximum(r.sum(-1, keepdims=True), 1e-9); q.put((x, r, A.cpu(np.ascontiguousarray(x["b"][:, 0, :NB]))))
[threading.Thread(target=work, daemon=True).start() for _ in range(NT)]; left = NT; t0 = last = time.time(); done = 0; buf = []; sh = 0; held = []; diff = []
def out(z):
    global done, buf, sh
    x, v = z; v = np.array(v); old = x["v"].astype(np.float32); diff.append(float(np.nanmean(np.abs(v - old) * (x["r"] > 0.05)) / max(np.mean(x["r"] > 0.05), 1e-9))) if len(diff) < 400 else 0; x["v"] = v; buf.append(x.reshape(-1)); done += x.size
    if sum(map(len, buf)) >= 20000: np.concatenate(buf).tofile(f"{a.out}/r_{sh:04d}.tmp"); os.rename(f"{a.out}/r_{sh:04d}.tmp", f"{a.out}/r_{sh:04d}.bin"); sh += 1; buf = []
while left:
    j = q.get()
    if j is None: left -= 1; continue
    x, r, c = j; v = A(mx.array(r), x["spr"].astype(np.float32), c); mx.async_eval(v); held.append((x, v))
    if len(held) > 2: out(held.pop(0))
    if time.time() - last > 20: last = time.time(); print(f"{done:,} labelled, {done / (last - t0):.0f} a second", flush=True)
[out(z) for z in held]
if buf: np.concatenate(buf).tofile(f"{a.out}/r_{sh:04d}.bin")
print(f"RESULT {done:,} relabelled in {time.time() - t0:.0f}s ({done / (time.time() - t0):.0f} a second); labels moved by {np.mean(diff):.4f} on average", flush=True); os._exit(0)
