"""
mNN-Divisive: divisive hierarchical clustering with group-wise m-nearest-neighbour growing.

Version 1.2.0. Two seed rules, both fixed before evaluation:
  seeds="trimmed"  (mNN-Divisive-E) density-trimmed farthest pair in the given dissimilarity
  seeds="geodesic" (mNN-Divisive-G) density-trimmed farthest pair in the shortest-path
                   (geodesic) dissimilarity of the symmetrised graph_k-nearest-neighbour graph

DEFINITION
  Leaf selection : split the current leaf with the most objects (ties: the leaf created first).
                   A leaf whose objects all have zero mutual dissimilarity is never split.
  Density        : rho(i) = dissimilarity from i to its q-th nearest neighbour, the object
                   itself EXCLUDED (q = knn = 5; q = s - 1 if the leaf is smaller).
  Trimming       : keep T = {i : rho(i) <= Q_{1-tau}}, Q = empirical quantile with linear
                   interpolation (Hyndman-Fan type 7, numpy default); tau = trim = 0.05.
  Seeds          : (s0, s1) = argmax over pairs i < j in T of the seed dissimilarity
                   (given D for "trimmed", geodesic distance for "geodesic"); among tied pairs
                   the lexicographically smallest (i, j) is taken, so s0 < s1 (local indices).
  Growing order  : next object = argmin over unlabelled p of
                   min_g mean_{r in W_g} d(p, r), W_g = last min(m, |S_g|) members of group g;
                   ties -> smallest index.
  Assignment     : delta_g(p) = mean of the min(m, |S_g|) smallest d(p, r), r in S_g;
                   p joins argmin_g delta_g(p); if delta_0 = delta_1, the group of the nearer
                   seed; if also d(p, s0) = d(p, s1), group 0 (the seed with the smaller index).
  m              : 10.
  All tie-breaks use object indices; for data in general position (no ties) the output does
  not depend on the order of the objects (permutation equivariance).

BACKENDS  "numba" (compiled, pip install numba), "numpy" (vectorised), "auto". Same partitions.

USAGE
  from mnn_divisive import MNNDivisive
  MNNDivisive(n_clusters=3).fit(X).labels_            # mNN-Divisive-E, Euclidean on X
  MNNDivisive(3, seeds="geodesic").fit_predict(X)     # mNN-Divisive-G
  MNNDivisive(3, metric="precomputed").fit_predict(D) # any dissimilarity matrix
  model.labels_at(k)                                  # level k of the hierarchy, 1 <= k <= K
  model.splits_info_                                  # per split: size, seed ids, child sizes
"""
import numpy as np
from sklearn.metrics import pairwise_distances

__all__ = ["MNNDivisive", "mnn_split", "trimmed_seeds", "geodesic_matrix"]
__version__ = "1.2.0"

# --------------------------------------------------------------------------- seeds
def _trim_keep(D, trim, knn):
    s = len(D)
    k = min(knn, s - 1)
    Dd = D.astype(float, copy=True)
    np.fill_diagonal(Dd, np.inf)                       # exclude the object itself
    rho = np.partition(Dd, k - 1, axis=1)[:, k - 1]    # k-th nearest OTHER object
    keep = np.flatnonzero(rho <= np.quantile(rho, 1 - trim))   # linear interpolation (type 7)
    return keep if len(keep) >= 2 else np.arange(s)

def trimmed_seeds(D, trim=0.05, knn=5, S=None):
    """Seeds = farthest pair (i < j) among density-trimmed objects; trimming uses D,
    the pair is chosen in S (defaults to D). Returns None if all dissimilarities are 0."""
    S = D if S is None else S
    keep = _trim_keep(D, trim, knn)
    sub = S[np.ix_(keep, keep)]
    iu = np.triu_indices(len(keep), 1)
    vals = sub[iu]
    if vals.size == 0 or vals.max() <= 0:
        return None
    t = int(np.argmax(vals))                           # first maximum = lexicographically smallest (i, j)
    return int(keep[iu[0][t]]), int(keep[iu[1][t]])

def geodesic_matrix(D, graph_k=10):
    """All-pairs shortest-path dissimilarities on the symmetrised graph_k-NN graph of D.
    Pairs in different connected components get (largest finite value) + d_ij, so they are
    farther apart than every connected pair and are ordered by the original dissimilarity
    (v1.2.0; v1.1.0 gave them all the same value, which made the seed choice depend on the
    input order when the graph was disconnected)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path
    s = len(D)
    k = min(graph_k, s - 1)
    Dd = D.astype(float, copy=True); np.fill_diagonal(Dd, np.inf)
    nn = np.argpartition(Dd, k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(s), k); cols = nn.ravel()
    w = D[rows, cols].astype(float)
    w[w <= 0] = 1e-12 * (D.max() if D.max() > 0 else 1.0)  # keep zero-length edges in the graph
    W = csr_matrix((w, (rows, cols)), shape=(s, s))
    W = W.maximum(W.T)
    G = shortest_path(W, method="D", directed=False)
    fin = np.isfinite(G)
    if not fin.all():
        gmax = G[fin].max() if fin.any() else 0.0
        G[~fin] = gmax + D[~fin]
    return G

# ------------------------------------------------------------------- numpy backend
def _split_numpy(D, m, s0, s1):
    n = len(D)
    lab = np.full(n, -1); lab[s0], lab[s1] = 0, 1
    mem = [np.empty(n, np.int64), np.empty(n, np.int64)]
    mem[0][0], mem[1][0] = s0, s1
    cnt = [1, 1]
    rsum = [D[:, s0].astype(float), D[:, s1].astype(float)]
    rsum[0][[s0, s1]] = np.inf; rsum[1][[s0, s1]] = np.inf
    for _ in range(n - 2):
        key = np.minimum(rsum[0] / min(m, cnt[0]), rsum[1] / min(m, cnt[1]))
        p = int(np.argmin(key))                         # ties -> smallest index
        sc = []
        for g in (0, 1):
            d = D[p, mem[g][:cnt[g]]]
            mg = min(m, cnt[g])
            if mg < len(d):
                d = np.partition(d, mg - 1)[:mg]
            sc.append(np.sort(d).mean())
        if sc[0] != sc[1]:
            g = int(sc[1] < sc[0])
        else:
            g = int(D[p, s1] < D[p, s0])                # equidistant seeds -> group 0
        lab[p] = g
        mem[g][cnt[g]] = p; cnt[g] += 1
        rsum[g] += D[:, p]
        if cnt[g] > m:
            rsum[g] -= D[:, mem[g][cnt[g] - m - 1]]
        rsum[0][p] = np.inf; rsum[1][p] = np.inf
    return lab

# ------------------------------------------------------------------- numba backend
try:
    from numba import njit

    @njit(cache=True)
    def _split_numba_kernel(D, m, s0, s1):
        n = D.shape[0]
        lab = np.full(n, -1, np.int64); lab[s0] = 0; lab[s1] = 1
        mem = np.empty((2, n), np.int64); mem[0, 0] = s0; mem[1, 0] = s1
        cnt = np.array([1, 1], np.int64)
        rs = np.empty((2, n))
        for i in range(n):
            rs[0, i] = D[i, s0]; rs[1, i] = D[i, s1]
        rs[0, s0] = np.inf; rs[1, s0] = np.inf; rs[0, s1] = np.inf; rs[1, s1] = np.inf
        best = np.empty(m)
        for _ in range(n - 2):
            w0 = min(m, cnt[0]); w1 = min(m, cnt[1])
            p = -1; kv = np.inf
            for i in range(n):
                a = rs[0, i] / w0; b = rs[1, i] / w1
                v = a if a < b else b
                if v < kv:
                    kv = v; p = i
            sc = np.empty(2)
            for g in range(2):
                mg = min(m, cnt[g]); filled = 0
                for t in range(cnt[g]):
                    d = D[p, mem[g, t]]
                    if filled < mg:
                        j = filled; filled += 1
                    elif d < best[mg - 1]:
                        j = mg - 1
                    else:
                        continue
                    while j > 0 and best[j - 1] > d:
                        best[j] = best[j - 1]; j -= 1
                    best[j] = d
                s = 0.0
                for t in range(mg):
                    s += best[t]
                sc[g] = s / mg
            if sc[0] != sc[1]:
                g = 1 if sc[1] < sc[0] else 0
            else:
                g = 1 if D[p, s1] < D[p, s0] else 0
            lab[p] = g
            mem[g, cnt[g]] = p; cnt[g] += 1
            old = mem[g, cnt[g] - m - 1] if cnt[g] > m else -1
            for i in range(n):
                rs[g, i] += D[i, p]
                if old >= 0:
                    rs[g, i] -= D[i, old]
            rs[0, p] = np.inf; rs[1, p] = np.inf
        return lab

    _HAS_NUMBA = True
except ImportError:                                           # pragma: no cover
    _HAS_NUMBA = False

def mnn_split(D, m=10, trim=0.05, knn=5, backend="auto", seeds="trimmed", graph_k=10, return_seeds=False):
    """Split the objects of D into two groups (labels 0/1). Returns None if D is all zeros
    (the objects cannot be separated)."""
    n = len(D)
    if n < 2:
        return None
    if n < 4:
        lab = np.zeros(n, int); lab[n // 2:] = 1
        return (lab, (0, n - 1)) if return_seeds else lab
    S = geodesic_matrix(D, graph_k) if seeds == "geodesic" else None
    sd = trimmed_seeds(D, trim, knn, S)
    if sd is None:
        return None
    s0, s1 = sd
    use_numba = (backend == "numba") or (backend == "auto" and _HAS_NUMBA)
    if use_numba:
        if not _HAS_NUMBA:
            raise ImportError("numba is not installed (pip install numba)")
        lab = _split_numba_kernel(np.ascontiguousarray(D, dtype=np.float64), m, s0, s1).astype(int)
    else:
        lab = _split_numpy(D, m, s0, s1)
    return (lab, (s0, s1)) if return_seeds else lab

# --------------------------------------------------------------------------- model
class MNNDivisive:
    """Divisive hierarchical clustering with group-wise m-NN growing."""

    def __init__(self, n_clusters=2, m=10, trim=0.05, knn=5, metric="euclidean",
                 seeds="trimmed", graph_k=10, backend="auto"):
        self.n_clusters, self.m, self.trim, self.knn = n_clusters, m, trim, knn
        self.metric, self.seeds, self.graph_k, self.backend = metric, seeds, graph_k, backend

    def fit(self, X, y=None):
        D = np.asarray(X, float) if self.metric == "precomputed" else pairwise_distances(X, metric=self.metric)
        n = len(D)
        leaves = [np.arange(n)]
        frozen = set()                         # leaves that cannot be split (identical objects)
        self.splits_, self.splits_info_ = [], []
        while len(leaves) < self.n_clusters:
            cand = [i for i, L in enumerate(leaves) if len(L) >= 2 and i not in frozen]
            if not cand:
                break
            i = max(cand, key=lambda t: (len(leaves[t]), -t))     # largest; ties -> earliest leaf
            L = leaves[i]
            out = mnn_split(D[np.ix_(L, L)], self.m, self.trim, self.knn, self.backend,
                            self.seeds, self.graph_k, return_seeds=True)
            if out is None:
                frozen.add(i); continue
            lab, (s0, s1) = out
            leaves.pop(i)
            frozen = {j - (j > i) for j in frozen}
            leaves += [L[lab == 0], L[lab == 1]]
            self.splits_.append((L, L[lab == 0], L[lab == 1]))
            self.splits_info_.append(dict(size=len(L), seeds=(int(L[s0]), int(L[s1])),
                                          sizes=(int((lab == 0).sum()), int((lab == 1).sum()))))
        self.n_samples_ = n
        self.labels_ = self.labels_at(len(leaves))
        return self

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_

    def labels_at(self, k):
        """Partition with k clusters from the same hierarchy (1 <= k <= number of leaves)."""
        leaves = [np.arange(self.n_samples_)]
        for parent, left, right in self.splits_[:max(0, k - 1)]:
            idx = next(i for i, L in enumerate(leaves) if len(L) == len(parent) and np.array_equal(L, parent))
            leaves.pop(idx); leaves += [left, right]
        lab = np.empty(self.n_samples_, int)
        for c, L in enumerate(leaves):
            lab[L] = c
        return lab
