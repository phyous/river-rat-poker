"""ctypes bridge to the Rust engine, and training-shard reading."""
import ctypes, glob, os, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parent.parent
L = ctypes.CDLL(os.environ.get("RR_LIB", str(ROOT / "work/bin/libengine.dylib")))
F = L.rr_nfeat()
sz, vp = ctypes.c_size_t, ctypes.c_void_p
nhand = lambda nb: (52 - nb) * (51 - nb) // 2
_p = lambda a: a.ctypes.data_as(vp)

def _boards(b):
    b = np.ascontiguousarray(b, np.uint8); return b, b.shape[1], b.shape[0]
def features(b):
    b, nb, c = _boards(b); o = np.empty((c, nhand(nb), F), np.float32); L.rr_features(_p(b), sz(nb), sz(c), _p(o)); return o
def equity(b):
    b, nb, c = _boards(b); o = np.empty((c, nhand(nb), nhand(nb)), np.float32); L.rr_equity(_p(b), sz(nb), sz(c), _p(o)); return o
def hands(b):
    b, nb, c = _boards(b); o = np.empty((c, nhand(nb), 2), np.uint8); L.rr_hands(_p(b), sz(nb), sz(c), _p(o)); return o
def ranges(b, per, seed):
    b, nb, c = _boards(b); o = np.empty((c, per, 2, nhand(nb)), np.float32); s = np.empty((c, per), np.float32)
    L.rr_ranges(_p(b), sz(nb), sz(c), sz(per), ctypes.c_uint64(seed), _p(o), _p(s)); return o, s

def canonical(b):
    b = np.array(b, np.uint8, order="C"); L.rr_canonical(_p(b), sz(b.shape[1]), sz(b.shape[0])); return b

class Shards:
    """Solved spots on disk: board[8] spr:f32 ranges f16[2][n] values f16[2][n]; `per` consecutive rows share a board."""
    def __init__(self, pattern, nb, per=4):
        n = nhand(nb); self.nb, self.per, self.pattern = nb, per, pattern
        self.dt = np.dtype([("b", "u1", 8), ("spr", "<f4"), ("r", "<f2", (2, n)), ("v", "<f2", (2, n))])
        self.refresh()
    def refresh(self):
        self.maps = [np.memmap(f, self.dt, "r") for f in sorted(glob.glob(self.pattern))]
        self.idx = np.array([(i, j) for i, m in enumerate(self.maps) for j in range(len(m) // self.per)], np.int32)
        return len(self.idx) * self.per
    def batch(self, rng, boards, lo=0, hi=None):  # lo, hi count boards
        a, b = lo, hi or len(self.idx)
        k = self.idx[rng.integers(a, b, boards)]
        rec = np.stack([self.maps[i][j * self.per:(j + 1) * self.per] for i, j in k])
        return rec["b"][:, 0, :self.nb], rec["spr"], rec["r"].astype(np.float32), rec["v"].astype(np.float32)
