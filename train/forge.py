"""The forge: self-play entirely on the GPU, wasting nothing.
Pots of similar depth are dealt the same flop in groups of eight. They share one betting tree, so every line of play stays
aligned across the group, down to the turn; board analysis, solving and labelling are shared eight ways.
Writes OUT/{flop,flop_end,turn,turn_end}: solved street starts, and every street end labelled by the next street's net.
python forge.py OUT --ef END_FLOP --et END_TURN --t TURN_START --r RIVER_START --pre 'PRE_END_FILES' --minutes M"""
import argparse, glob, os, queue, threading, time
import numpy as np, mlx.core as mx, rr
from gpu_solve import GpuSolver, load_net
from fast import Averager
ap = argparse.ArgumentParser(); ap.add_argument("out"); [ap.add_argument("--" + k) for k in ("ef", "et", "t", "r", "pre")]; ap.add_argument("--minutes", type=float, default=5); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--flops", type=int, default=32); ap.add_argument("--lines", type=int, default=8); ap.add_argument("--iters", type=int, default=160); ap.add_argument("--turns", type=int, default=4, help="turn batches grown from each flop batch"); ap.add_argument("--keep", type=int, default=12); ap.add_argument("--deep", type=float, default=0.0, help="lean towards growing turns from deep pots: weight = depth to this power")
a = ap.parse_args(); G, B = a.lines, a.flops; rng = np.random.default_rng([a.seed, 77]); n0, n3, n4 = 1326, rr.nhand(3), rr.nhand(4)
P = np.concatenate([np.fromfile(f, rr.Shards("/x", 0).dt) for f in sorted(glob.glob(a.pre))]); order = np.argsort(P["spr"], kind="stable"); print(len(P), "preflop endings", flush=True)
combo = np.array([(lo, hi) for hi in range(52) for lo in range(hi)]); code = np.zeros((52, 52), np.int32); code[combo[:, 0], combo[:, 1]] = np.arange(1326)
SF, ST = GpuSolver(load_net(a.ef)), GpuSolver(load_net(a.et)); AF, AT = Averager(a.t), Averager(a.r); fl = {}
def flop_parts(b):
    k = b.tobytes()
    if len(fl) > 120:                # each flop's preparation holds about 125 MB
        for z in list(fl)[:30]: fl.pop(z, None)
    if k not in fl: x = b[None]; q = fl[k] = (rr.features(x)[0], rr.equity(x)[0].astype(np.float16), rr.hands(x)[0].astype(np.int32), AF.cpu(x)); return q
    return fl[k]
class Out:
    def __init__(s, name, nb): s.dt, s.d, s.k, s.buf, s.n = rr.Shards("/x", nb).dt, f"{a.out}/{name}", 0, [], 0; s.nb = nb; os.makedirs(s.d, exist_ok=True)
    def add(s, b, r, spr, v):      # b [B,nb]; r, v [B,G,2,n]; spr [B,G]: all situations of a board stay together
        g = r.shape[1]; x = np.zeros(len(b) * g, s.dt); x["b"][:, :s.nb] = np.repeat(b, g, 0); x["spr"] = np.asarray(spr).reshape(-1); q = r.reshape(-1, 2, r.shape[-1]); x["r"] = q / np.maximum(q.max(-1, keepdims=True), 1e-20); x["v"] = v.reshape(q.shape); s.buf.append(x); s.n += len(x)
        if sum(map(len, s.buf)) >= 20000: s.flush()
    def flush(s):
        if s.buf: np.concatenate(s.buf).tofile(f"{s.d}/x{a.seed}_{s.k:04d}.tmp"); os.rename(f"{s.d}/x{a.seed}_{s.k:04d}.tmp", f"{s.d}/x{a.seed}_{s.k:04d}.bin"); s.k += 1; s.buf = []
O = {k: Out(k, nb) for k, nb in (("flop", 3), ("flop_end", 3), ("turn", 4), ("turn_end", 4))}
def deal(k):                       # one flop batch, prepared on the CPU
    g = np.random.default_rng([a.seed, k]); at = int(g.integers(0, len(P) - 4 * B * G)); ix = g.permutation(order[at:at + 4 * B * G])[: B * G]; b = rr.canonical(np.stack([g.permutation(52)[:3] for _ in range(B)]).astype(np.uint8)); p = [flop_parts(x) for x in b]
    r = P["r"][ix].astype(np.float32).reshape(B, G, 2, n0); c = np.stack([code[q[2][:, 0], q[2][:, 1]] for q in p]); r = np.take_along_axis(r, c[:, None, None].repeat(G, 1).repeat(2, 2), -1); r = r * np.exp(0.15 * g.normal(size=r.shape)).astype(np.float32); r /= r.sum(-1, keepdims=True)
    return b, r, float(np.median(P["spr"][ix])), np.stack([q[0] for q in p]), np.stack([q[1] for q in p]), p
def ends(lr, snap, spr):           # leaf reaches (final strategies, and one moment mid-solve) -> chosen lines [B,K,G,2,n] summing to 1, their depths and how often they are reached
    l = mx.concatenate([mx.stack(lr, 3), mx.stack(snap, 3)], 1); z = l.sum(-1); w, top = (np.array(x) for x in (mx.sqrt(z[..., 0] * z[..., 1]).mean((0, 2)), z.max(-1).mean((0, 2)))); N = len(spr); spr = np.tile(spr, 2)
    ok = np.where((top > 1e-3) & (spr > 0.02))[0]; A, M = ok[ok < N], ok[ok >= N]; third = a.keep // 3
    if not len(A): return None, None, None
    A = A[np.argsort(-w[A])]; rare = A[third:]; pick = np.concatenate([A[:third], rng.permutation(rare)[:third], rng.permutation(M)[:third]]).astype(int)      # a third common lines, a third any line, a third mid-solve
    x = mx.take(l, mx.array(pick.astype(np.int32)), axis=1); s = x.sum(-1, keepdims=True); x = mx.where(s > 1e-12, x / mx.maximum(s, 1e-20), 1 / x.shape[-1])   # an empty range is read as "anything", exactly as the solver does
    return np.array(x), spr[pick].astype(np.float32), w[pick]
def split(b, l, k, g):             # grow a turn batch from line k: one new card per board, all eight pots see it
    c = np.array([g.choice([c for c in range(52) if c not in x]) for x in b], np.uint8); nb = np.concatenate([b, c[:, None]], 1); h3, h4 = rr.hands(b).astype(int), rr.hands(nb).astype(int); m = np.zeros((len(b), 2704), int); np.put_along_axis(m, h3[..., 0] * 52 + h3[..., 1], np.broadcast_to(np.arange(n3), (len(b), n3)), 1)
    f = np.take_along_axis(m, h4[..., 0] * 52 + h4[..., 1], 1); r = np.take_along_axis(l[:, k], f[:, None, None].repeat(G, 1).repeat(2, 2), -1); s = r.sum(-1, keepdims=True); ok = (s > 1e-12).all((1, 2, 3)); return nb, r / np.maximum(s, 1e-20), ok
q = queue.Queue(3); stop = False
def feeder(j):
    k = j
    while not stop: x = deal(k); q.put(x); k += 2
for j in range(2): threading.Thread(target=feeder, args=(j,), daemon=True).start()
qa = queue.Queue(6); qb = queue.Queue(6); QT = 8
def prep():
    while True: b, x, s = qa.get(); qb.put((b, x, s, [AT.cpu(b[i:i + QT]) for i in range(0, len(b), QT)]))
threading.Thread(target=prep, daemon=True).start(); t0 = time.time(); pend = 0; T = dict(solve=0.0, label=0.0, wait=0.0); last = t0; rounds = 0
def label_turn(j):
    b, x, s, cs = j; g = x.shape[1]; t = time.time(); v = [AT(mx.array(x[i * QT:(i + 1) * QT]), np.broadcast_to(s, (len(x[i * QT:(i + 1) * QT]), g)).astype(np.float32), c) for i, c in enumerate(cs)]; mx.eval(v); O["turn_end"].add(b, x, np.broadcast_to(s, (len(b), g)), np.concatenate([np.array(z) for z in v])); T["label"] += time.time() - t
snap = lambda: int(rng.integers(4, a.iters))
while time.time() - t0 < a.minutes * 60:
    t = time.time(); b, r, spr, f, M, p = q.get(); T["wait"] += time.time() - t; t = time.time(); v, lr, tr = SF.solve(b, r, spr, iters=a.iters, f=f, M=M.astype(np.float32), snap=snap()); l, sl, w = ends(lr, SF.snap, tr.leaf_spr); T["solve"] += time.time() - t; O["flop"].add(b, r, np.full((B, G), spr), v)
    if l is None: continue
    x = l.reshape(B, -1, 2, n3); sp = np.repeat(sl, G); t = time.time()
    y = [AF(mx.array(x[i:i + 1]), sp[None], p[i][3]) for i in range(B)]; mx.eval(y); O["flop_end"].add(b, x, np.broadcast_to(sp, (B, len(sp))), np.concatenate([np.array(z) for z in y])); T["label"] += time.time() - t
    pw = np.sqrt(np.maximum(w, 1e-3)) * sl ** a.deep; ks = rng.choice(len(w), size=a.turns, p=pw / pw.sum())
    for k in ks:
        nb, rt, ok = split(b, l, k, rng); nb, rt = nb[ok], rt[ok]
        if len(nb) < B // 2: continue
        t = time.time(); v, lr, tt = ST.solve(nb, rt.astype(np.float32), float(sl[k]), iters=a.iters, snap=snap()); lt, st, _ = ends(lr, ST.snap, tt.leaf_spr); T["solve"] += time.time() - t; O["turn"].add(nb, rt, np.full(rt.shape[:2], sl[k]), v)
        while qa.full(): label_turn(qb.get()); pend -= 1      # never wait on a full queue while the other end waits on us
        if lt is not None: qa.put((nb, lt.reshape(len(nb), -1, 2, n4), np.repeat(st, G))); pend += 1
        while not qb.empty(): label_turn(qb.get()); pend -= 1
    rounds += 1
    if time.time() - last > 20: last = time.time(); e = last - t0; print(f"{e / 60:.1f} min: " + ", ".join(f"{k} {o.n:,} ({o.n / e:.0f}/s)" for k, o in O.items()) + "; share of time " + " ".join(f"{k} {v / e:.0%}" for k, v in T.items()), flush=True)
while pend: label_turn(qb.get()); pend -= 1
stop = True; [o.flush() for o in O.values()]; e = time.time() - t0; print("RESULT " + ", ".join(f"{k} {o.n:,}" for k, o in O.items()) + f" in {e:.0f}s: {(O['flop'].n + O['turn'].n) / e:.0f} solves/s, {(O['flop_end'].n + O['turn_end'].n) / e:.0f} labelled street ends/s", flush=True); os._exit(0)
