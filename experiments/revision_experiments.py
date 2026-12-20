"""
Experiments of the revised mNN-Divisive paper (v1.2.0).

Uses mnn_divisive.py (v1.2.0) and benchmark.py (loaders, protocol, reference splitters) from the
repository root. Optional packages: numba (fast mNN and edit distance), genieclust, ucimlrepo,
dtaidistance (fast DTW), psutil.

EXPERIMENTS  (python experiments/revision_experiments.py --exp <name> [options])
  main         90 development datasets + 12 held-out cdc datasets; every method that can take a
               dissimilarity matrix is given the SAME matrix D (Genie, Ward and divisive Ward via D);
               only bisecting k-means, divisive GMM and PDDP use feature vectors.
  grid         mNN configurations: order x m (incl. m proportional to cluster size) x seeds,
               tau x q, leaf rule; used for sensitivity and leave-one-family-out (LOFO)
               selection.
  ablation     one-component-at-a-time ablation from E and G: seeds, assignment, order.
  leaf         all divisive algorithms under the same leaf-selection policy.
  budgets      restart budgets of stochastic splitters; Genie Gini threshold.
  hierarchy    quality of the whole hierarchy: ARI at k = 2..Kmax, mean over 2..K,
               best cut, K estimated by the silhouette; balance of splits.
  stability    seed / first-split changes across subsamples; input permutations;
               perturbed, duplicated and outlier-contaminated data.
  scalability  controlled synthetic data: n, d, K, m, imbalance; clustering-only and
               end-to-end time, peak memory.
  noneuclid    held-out non-Euclidean data: UCR time series (DTW), DNA strings (edit
               distance), stochastic-block-model graphs (hop and Jaccard).

OUTPUT  --out (default rev_out)/<exp>/... raw CSV files; analyse with analysis/analyse.py.

EXAMPLE (all experiments take several hours on a 16-core PC; run them in any order)
  python experiments/revision_experiments.py --exp main      --gb_root clustering-data-v1 --uci_cache uci_cache
  python experiments/revision_experiments.py --exp noneuclid --ucr_root UCRArchive_2018
  python experiments/revision_experiments.py --exp all       --gb_root clustering-data-v1 --ucr_root UCRArchive_2018
"""
import argparse, glob, gzip, json, os, sys, time, tracemalloc, warnings
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark as B
import mnn_divisive as MD
from mnn_divisive import MNNDivisive
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.cluster import SpectralClustering, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_score, pairwise_distances
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
E_NAME, G_NAME = "mNN-Divisive-E", "mNN-Divisive-G"

# ============================================================== general mNN splitter
def _seeds(D, mode, tau, q, rng, graph_k=10):
    s = len(D)
    if mode == "trimmed":
        return MD.trimmed_seeds(D, tau, q)
    if mode == "geodesic":
        return MD.trimmed_seeds(D, tau, q, MD.geodesic_matrix(D, graph_k))
    if mode == "untrimmed":
        return MD.trimmed_seeds(D, 0.0, q)
    if mode == "medoid":                        # medoid + farthest trimmed object from it
        keep = MD._trim_keep(D, tau, q); med = int(np.argmin(D.sum(1)))
        c = np.full(s, -1.0); c[keep] = D[med, keep]; c[med] = -1
        j = int(np.argmax(c)); return (min(med, j), max(med, j)) if D[med, j] > 0 else None
    if mode == "random":
        i, j = rng.choice(s, 2, replace=False); return (int(min(i, j)), int(max(i, j)))
    raise ValueError(mode)

def general_split(D, m=10, order="recent", seeds="trimmed", assign="groupwise",
                  tau=0.05, q=5, rng=None, graph_k=10):
    """mNN split with interchangeable components (ablation and sensitivity runs).
    m may be an int or a string 'p0.05' = ceil(0.05 * cluster size)."""
    n = len(D)
    if n < 4:
        lab = np.zeros(n, int); lab[n // 2:] = 1; return lab
    if isinstance(m, str):
        m = max(1, int(np.ceil(float(m[1:]) * n)))
    sd = _seeds(D, seeds, tau, q, rng or np.random.RandomState(0), graph_k)
    if sd is None:
        return None
    s0, s1 = sd
    if assign == "groupwise" and order == "recent":
        return MD._split_numpy(D, m, s0, s1)            # the frozen fast path
    if assign == "nearest_seed":
        lab = (D[:, s1] < D[:, s0]).astype(int); lab[s0], lab[s1] = 0, 1; return lab
    lab = np.full(n, -1); lab[s0], lab[s1] = 0, 1
    mem = [[s0], [s1]]; L = np.zeros(n, bool); L[[s0, s1]] = True
    rsum = [D[:, s0].astype(float), D[:, s1].astype(float)]
    dnear = np.minimum(D[:, s0], D[:, s1]).astype(float)
    queue = [p for p in np.argsort(np.minimum(D[:, s0], D[:, s1]), kind="stable") if not L[p]]
    qi = 0
    for _ in range(n - 2):
        if order == "recent":
            key = np.minimum(rsum[0] / min(m, len(mem[0])), rsum[1] / min(m, len(mem[1])))
            key = np.where(L, np.inf, key); p = int(np.argmin(key))
        elif order == "dynamic":
            key = np.where(L, np.inf, dnear); p = int(np.argmin(key))
        elif order == "seed":
            p = int(queue[qi]); qi += 1
        else:
            raise ValueError(order)
        if assign == "groupwise":
            sc = [np.sort(D[p, mem[g]])[:min(m, len(mem[g]))].mean() for g in (0, 1)]
            g = int(sc[1] < sc[0]) if sc[0] != sc[1] else int(D[p, s1] < D[p, s0])
        elif assign == "whole_group":
            sc = [D[p, mem[g]].mean() for g in (0, 1)]
            g = int(sc[1] < sc[0]) if sc[0] != sc[1] else int(D[p, s1] < D[p, s0])
        elif assign == "pooled_vote":                   # plain m-NN vote over all labelled objects
            Li = np.flatnonzero(L); dl = D[p, Li]; k = min(m, len(Li))
            nn = Li[np.argsort(dl, kind="stable")[:k]]; v1 = (lab[nn] == 1).sum(); v0 = k - v1
            g = int(v1 > v0) if v1 != v0 else int(D[p, s1] < D[p, s0])
        else:
            raise ValueError(assign)
        lab[p] = g; L[p] = True; mem[g].append(p)
        rsum[g] += D[:, p]
        if len(mem[g]) > m:
            rsum[g] -= D[:, mem[g][-m - 1]]
        dnear = np.minimum(dnear, D[:, p])
    return lab

def divisive_tree(D, Kmax, splitter, leaf="size", X=None, seed=0):
    """Generic divisive tree; returns list of level labelings (index k-1 -> k clusters)
    and the list of split sizes. splitter(Xs, Ds, rng) -> 0/1 labels or None."""
    rng = np.random.RandomState(seed)
    n = len(D); leaves = [np.arange(n)]; frozen = set()
    levels = [np.zeros(n, int)]; sizes = []
    while len(leaves) < Kmax:
        cand = [i for i, L in enumerate(leaves) if len(L) >= 2 and i not in frozen]
        if not cand:
            break
        i = max(cand, key=lambda t: (B.leaf_score(leaves[t], D, X, leaf), -t))
        L = leaves[i]
        lab = splitter(None if X is None else X[L], D[np.ix_(L, L)], rng)
        if lab is None or np.min(lab) == np.max(lab):
            if lab is None or len(L) < 2:
                frozen.add(i); continue
            lab = np.zeros(len(L), int); lab[len(L) // 2:] = 1
        leaves.pop(i); frozen = {j - (j > i) for j in frozen}
        leaves += [L[lab == 0], L[lab == 1]]; sizes.append(len(L))
        cur = np.empty(n, int)
        for c, LL in enumerate(leaves):
            cur[LL] = c
        levels.append(cur)
    return levels, sizes

# ==================================================================== reference methods
def genie(k, g=0.3, X=None, D=None):
    import genieclust
    if D is not None:
        for kw in ({"metric": "precomputed"}, {"affinity": "precomputed"}):
            try:
                return np.asarray(genieclust.Genie(n_clusters=k, gini_threshold=g, **kw).fit_predict(D))
            except TypeError:
                continue
        raise RuntimeError("genieclust does not accept a precomputed matrix in this version")
    return np.asarray(genieclust.Genie(n_clusters=k, gini_threshold=g).fit_predict(X))

def lumbermark_fit(k, X):
    """Lumbermark (Gagolewski, 2026), divisive MST-based; package 'lumbermark' (PyPI)."""
    import lumbermark as lm
    cls = getattr(lm, "Lumbermark", None)
    if cls is None:
        cls = next(getattr(lm, n) for n in dir(lm) if n.lower() == "lumbermark")
    return np.asarray(cls(n_clusters=k).fit_predict(X))

def agglo_D(D, k, method):
    Z = linkage(squareform(D, checks=False), method=method)
    return fcluster(Z, k, "maxclust") - 1

def split_ward_D(Xs, D, rng):
    return agglo_D(D, 2, "ward")

def kmeans_split_n(n_init):
    return lambda Xs, D, rng: KMeans(2, n_init=n_init, random_state=rng.randint(1 << 30)).fit_predict(Xs)

def gmm_split_n(n_init):
    return lambda Xs, D, rng: GaussianMixture(2, n_init=n_init, reg_covar=1e-4,
                                              random_state=rng.randint(1 << 30)).fit_predict(Xs)

def kmedoids_split_n(n_init):
    return lambda Xs, D, rng: B.kmedoids(D, 2, rng, n_init=n_init)

def proposed(seeds_list=("trimmed", "geodesic"), backend="auto"):
    nm = {"trimmed": E_NAME, "geodesic": G_NAME}
    return {nm[s]: ((lambda s_: lambda X, D, k, r: MNNDivisive(k, metric="precomputed", seeds=s_,
                                                              backend=backend).fit_predict(D))(s), False)
            for s in seeds_list}

def hierarchical_refs(distance_only=False):
    A = {
        "Genie": (lambda X, D, k, s: genie(k, 0.3, D=D), False),
        "Average linkage": (lambda X, D, k, s: agglo_D(D, k, "average"), False),
        "Complete linkage": (lambda X, D, k, s: agglo_D(D, k, "complete"), False),
        "Single linkage": (lambda X, D, k, s: agglo_D(D, k, "single"), False),
        "DIANA": (lambda X, D, k, s: B.divisive(X, D, k, B.split_diana, split_rule="diameter", seed=s), False),
        "Divisive 2-medoids": (lambda X, D, k, s: B.divisive(X, D, k, B.split_kmedoids, seed=s), False),
    }
    if not distance_only:                       # valid for Euclidean D only / need features
        A["Ward linkage"] = (lambda X, D, k, s: agglo_D(D, k, "ward"), False)
        A["Divisive Ward"] = (lambda X, D, k, s: B.divisive(X, D, k, split_ward_D, seed=s), False)
        A["Bisecting k-means"] = (lambda X, D, k, s: B.divisive(X, D, k, B.split_kmeans, seed=s), True)
        A["Divisive GMM"] = (lambda X, D, k, s: B.divisive(X, D, k, B.split_gmm, seed=s), True)
        A["PDDP"] = (lambda X, D, k, s: B.divisive(X, D, k, B.split_pddp, seed=s), True)
        A["Lumbermark"] = (lambda X, D, k, s: lumbermark_fit(k, X), True)
    return A

def flat_refs(distance_only=False):
    A = {"k-medoids": (lambda X, D, k, s: B.kmedoids(D, k, np.random.RandomState(s)), False),
         "Spectral (10-NN graph)": (lambda X, D, k, s: SpectralClustering(
             k, affinity="precomputed_nearest_neighbors", n_neighbors=min(10, len(D) - 1),
             assign_labels="cluster_qr", random_state=s).fit_predict(D), False)}
    if not distance_only:
        A["k-means"] = (lambda X, D, k, s: KMeans(k, n_init=10, random_state=s).fit_predict(X), True)
        A["Gaussian mixture"] = (lambda X, D, k, s: GaussianMixture(k, n_init=3, reg_covar=1e-4,
                                                                    random_state=s).fit_predict(X), True)
    return A

METHOD_RE = None

def keep(A):
    """Restrict a method dict to names matching --methods (used to re-run single methods)."""
    if METHOD_RE is None:
        return A
    import re
    return {k: v for k, v in A.items() if re.search(METHOD_RE, k)}

def drop_unavailable(A):
    """Remove methods whose package is missing (reported), keep the rest."""
    X = np.random.RandomState(0).randn(40, 2); X[20:] += 4
    D = pairwise_distances(X); out = {}
    for nm, (f, feat) in A.items():
        try:
            f(X, D, 2, 0); out[nm] = (f, feat)
        except Exception as e:
            print(f"  [skip] {nm}: {type(e).__name__}: {e}")
    return out

# ============================================================================ datasets
def _filter(ds, a):
    if a.only:
        import re
        ds = [d for d in ds if re.search(a.only, d["name"])]
    return ds

def dev_datasets(a):
    ds = B.synthetic_datasets() + B.uci_datasets(a.uci_names, a.uci_cache) + \
         B.gagolewski_datasets(a.gb_root, ["fcps", "wut", "graves", "sipu", "other"])
    return _filter(ds, a)

def heldout_cdc(a):
    ds = B.gagolewski_datasets(a.gb_root, ["cdc"])
    ds = _filter(ds, a)
    for d in ds:
        d["kind"] = "cdc (held-out)"
    if not ds:
        print("  [info] no cdc battery found - update clustering-data-v1 to version >= 1.2.0")
    return ds

def family(ds_name, kind):
    return kind

# ---------------------------------------------------------------- non-Euclidean data
UCR_LIST = ["ArrowHead", "BME", "Beef", "CBF", "Car", "Coffee", "DiatomSizeReduction", "ECG200",
            "ECGFiveDays", "FaceFour", "GunPoint", "ItalyPowerDemand", "Lightning2", "Lightning7",
            "Meat", "MoteStrain", "OliveOil", "Plane", "SonyAIBORobotSurface1",
            "SonyAIBORobotSurface2", "Symbols", "SyntheticControl", "ToeSegmentation1", "Trace",
            "TwoLeadECG", "UMD", "Wine"]            # fixed before any non-Euclidean run

def _znorm(S):
    mu = np.nanmean(S, 1, keepdims=True); sd = np.nanstd(S, 1, keepdims=True)
    return (S - mu) / np.where(sd > 0, sd, 1)

def _resample(S, L):
    out = np.empty((len(S), L))
    for i, s in enumerate(S):
        s = s[~np.isnan(s)]
        out[i] = np.interp(np.linspace(0, len(s) - 1, L), np.arange(len(s)), s)
    return out

def dtw_matrix(S, window=0.1, chunk=4000):
    """DTW (squared point cost, sqrt of path cost), Sakoe-Chiba band window x length."""
    n, L = S.shape
    w = max(1, int(round(window * L)))
    try:
        from dtaidistance import dtw as _dtw
        D = np.asarray(_dtw.distance_matrix_fast(S.astype(np.double), window=w + 1, compact=False))
        np.fill_diagonal(D, 0); return np.minimum(D, D.T)
    except ImportError:
        pass
    I, J = np.triu_indices(n, 1); out = np.zeros(len(I)); ii = np.arange(L + 1)
    for c0 in range(0, len(I), chunk):
        a, b = S[I[c0:c0 + chunk]], S[J[c0:c0 + chunk]]; P = len(a)
        d2 = np.full((P, L + 1), np.inf); d2[:, 0] = 0; d1 = np.full((P, L + 1), np.inf)
        for t in range(2, 2 * L + 1):
            lo, hi = max(1, t - L), min(L, t - 1); i = ii[lo:hi + 1]; j = t - i
            cur = np.full((P, L + 1), np.inf); ok = np.abs(i - j) <= w
            if ok.any():
                i, j = i[ok], j[ok]
                cur[:, i] = (a[:, i - 1] - b[:, j - 1]) ** 2 + np.minimum(np.minimum(d2[:, i - 1], d1[:, i - 1]), d1[:, i])
            d2, d1 = d1, cur
        out[c0:c0 + P] = np.sqrt(d1[:, L])
    D = np.zeros((n, n)); D[I, J] = out; D[J, I] = out
    return D

def read_ts(path):
    """Reader for the univariate .ts format (timeseriesclassification.com / sktime):
    header lines start with '@', data lines are 'v1,v2,...,vn:label'; '?' or NaN = missing;
    series of different lengths are padded with NaN."""
    series, labels, in_data = [], [], False
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if not in_data:
                if line.lower().startswith("@data"):
                    in_data = True
                continue
            parts = line.split(":")
            if len(parts) > 2:
                raise ValueError(f"{path}: multivariate series are not supported")
            vals = [float("nan") if v.strip() in ("?", "") else float(v) for v in parts[0].split(",")]
            series.append(vals); labels.append(parts[-1].strip())
    L = max(len(v) for v in series)
    S = np.full((len(series), L), np.nan)
    for i, v in enumerate(series):
        S[i, :len(v)] = v
    return S, np.array(labels)

def ucr_datasets(root, names, max_n=1000, Lmax=256, window=0.1, cache="dtw_cache"):
    os.makedirs(cache, exist_ok=True); out = []
    for nm in names:
        parts = []
        for split in ("TRAIN", "TEST"):
            p_tsv, p_ts = os.path.join(root, nm, f"{nm}_{split}.tsv"), os.path.join(root, nm, f"{nm}_{split}.ts")
            if os.path.exists(p_tsv):
                A = pd.read_csv(p_tsv, sep="\t", header=None).to_numpy(float)
                parts.append((A[:, 1:], A[:, 0].astype(str)))
            elif os.path.exists(p_ts):
                parts.append(read_ts(p_ts))
        if not parts:
            print(f"  [skip] UCR {nm}: not found (looked for {nm}_TRAIN/TEST .tsv or .ts in {os.path.join(root, nm)})"); continue
        Lmx = max(p[0].shape[1] for p in parts)
        S = np.vstack([np.pad(p[0], ((0, 0), (0, Lmx - p[0].shape[1])), constant_values=np.nan) for p in parts])
        y = pd.factorize(np.concatenate([p[1] for p in parts]))[0]
        if len(y) > max_n:
            idx = next(StratifiedShuffleSplit(1, train_size=max_n, random_state=0).split(S, y))[0]; S, y = S[idx], y[idx]
        L = int(min(Lmax, np.sum(~np.isnan(S), 1).max())); S = _znorm(_resample(S, L))
        cf = os.path.join(cache, f"{nm}_n{len(y)}_L{L}_w{window}.npy")
        D = np.load(cf) if os.path.exists(cf) else dtw_matrix(S, window)
        np.save(cf, D)
        out.append(dict(name=f"ucr/{nm}", kind="time series (DTW)", X=np.arange(len(y), dtype=float)[:, None],
                        labels=[pd.factorize(y)[0]], noise=False, metric="dtw", D=D))
    return out

# edit distance -------------------------------------------------------------
try:
    from numba import njit
    @njit(cache=True)
    def _lev(a, la, b, lb):
        prev = np.arange(lb + 1); cur = np.empty(lb + 1, np.int64)
        for i in range(1, la + 1):
            cur[0] = i
            for j in range(1, lb + 1):
                c = 0 if a[i - 1] == b[j - 1] else 1
                x = prev[j] + 1; y = cur[j - 1] + 1; z = prev[j - 1] + c
                cur[j] = x if x < y else y
                if z < cur[j]: cur[j] = z
            for j in range(lb + 1): prev[j] = cur[j]
        return prev[lb]
    @njit(cache=True)
    def _lev_matrix(A, lens):
        n = A.shape[0]; D = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d = _lev(A[i], lens[i], A[j], lens[j]); D[i, j] = d; D[j, i] = d
        return D
except ImportError:
    _lev_matrix = None

def edit_distance_matrix(seqs):
    alph = {c: i for i, c in enumerate(sorted(set("".join(seqs))))}
    lens = np.array([len(s) for s in seqs]); A = np.full((len(seqs), lens.max()), -1, np.int64)
    for i, s in enumerate(seqs):
        A[i, :len(s)] = [alph[c] for c in s]
    if _lev_matrix is not None:
        return _lev_matrix(A, lens)
    print("  [info] numba missing: slow pure-Python edit distance")
    n = len(seqs); D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            a, b = seqs[i], seqs[j]; prev = list(range(len(b) + 1))
            for x in range(1, len(a) + 1):
                cur = [x] + [0] * len(b)
                for y in range(1, len(b) + 1):
                    cur[y] = min(prev[y] + 1, cur[y - 1] + 1, prev[y - 1] + (a[x - 1] != b[y - 1]))
                prev = cur
            D[i, j] = D[j, i] = prev[-1]
    return D

def string_datasets(cache="strings_cache", max_n=1000):
    """Real: UCI splice junctions (id 69) and promoters (id 67) via ucimlrepo (cached).
    Synthetic: motif families with substitutions and insertions/deletions (fixed generator)."""
    os.makedirs(cache, exist_ok=True); out = []
    for nm, uid, key in [("splice", 69, "splice"), ("promoters", 67, "promoter")]:
        path = os.path.join(cache, f"{nm}.csv")
        if not os.path.exists(path):
            try:
                from ucimlrepo import fetch_ucirepo
                r = fetch_ucirepo(id=uid)
                if key not in str(r.metadata.name).lower():
                    print(f"  [skip] UCI id {uid} is '{r.metadata.name}'"); continue
                F, T = r.data.features, r.data.targets
                if T is None or T.shape[1] == 0:                            # label stored among features
                    lc = [c for c in F.columns if "class" in str(c).lower()]
                    T, F = F[lc], F.drop(columns=lc)
                F = F[[c for c in F.columns if not any(w in str(c).lower() for w in ("name", "instance", "id"))]]
                L = F.astype(str).apply(lambda s: s.str.strip().str.len().mean())
                if (L <= 1.5).mean() > 0.8:                                  # one column per position
                    seq = F.astype(str).apply(lambda s: s.str.strip()).agg("".join, axis=1)
                else:
                    seq = F[L.idxmax()].astype(str)
                seq = seq.str.replace(r"\s+", "", regex=True).str.upper()
                print(f"  {nm}: {len(seq)} sequences, length {seq.str.len().min()}-{seq.str.len().max()}, "
                      f"labels {T.iloc[:, 0].astype(str).value_counts().to_dict()}")
                if seq.str.len().median() < 20:
                    print(f"  [skip] {nm}: sequences too short, loader needs checking"); continue
                pd.DataFrame({"seq": seq, "label": T.iloc[:, 0].astype(str)}).to_csv(path, index=False)
            except Exception as e:
                print(f"  [skip] {nm}: {e}"); continue
        df = pd.read_csv(path)
        if len(df) > max_n:
            idx = next(StratifiedShuffleSplit(1, train_size=max_n, random_state=0).split(df, df.label))[0]
            df = df.iloc[idx]
        D = edit_distance_matrix(df.seq.tolist())
        out.append(dict(name=f"dna/{nm}", kind="strings (edit)", X=np.arange(len(df), dtype=float)[:, None],
                        labels=[pd.factorize(df.label)[0]], noise=False, metric="edit", D=D))
    rng = np.random.RandomState(2026)
    def mutate(src, mu):
        t = []
        for ch in src:
            u = rng.rand()
            if u < mu / 3: continue                                        # deletion
            t.append(rng.choice(list("ACGT")) if u < 2 * mu / 3 else ch)   # substitution
            if rng.rand() < mu / 3: t.append(rng.choice(list("ACGT")))     # insertion
        return "".join(t)
    for K in (2, 4):
        root = "".join(rng.choice(list("ACGT"), 60))
        motifs = [mutate(root, 0.4) for _ in range(K)]                     # related families
        for mu in (0.2, 0.3, 0.4, 0.5, 0.6):
            seqs, y = [], []
            for c in range(K):
                for _ in range(400 // K):
                    seqs.append(mutate(motifs[c], mu)); y.append(c)
            D = edit_distance_matrix(seqs)
            out.append(dict(name=f"dna/synthetic_K{K}_mu{mu:.2f}", kind="strings (edit)",
                            X=np.arange(len(y), dtype=float)[:, None], labels=[np.array(y)],
                            noise=False, metric="edit", D=D))
    return out

def graph_datasets(n=600):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path
    rng = np.random.RandomState(2026); out = []
    for K in (2, 4, 6):
        for pin, pout in ((0.10, 0.01), (0.10, 0.02)):
            for bal in ("balanced", "imbalanced"):
                w = np.ones(K) if bal == "balanced" else np.geomspace(1, 4, K)
                sizes = np.maximum(10, np.round(n * w / w.sum()).astype(int)); y = np.repeat(np.arange(K), sizes)
                N = len(y); P = np.where(y[:, None] == y[None, :], pin, pout)
                A = np.triu(rng.rand(N, N) < P, 1); A = A | A.T
                hop = shortest_path(csr_matrix(A.astype(float)), unweighted=True, directed=False)
                hop[np.isinf(hop)] = np.nanmax(hop[np.isfinite(hop)]) + 1
                Ac = A | np.eye(N, dtype=bool); inter = Ac.astype(float) @ Ac.T.astype(float)
                deg = Ac.sum(1); jac = 1 - inter / (deg[:, None] + deg[None, :] - inter)
                np.fill_diagonal(jac, 0)
                tag = f"K{K}_p{pin:.2f}-{pout:.2f}_{bal}"
                for dname, D in (("hop", hop), ("jaccard", jac)):
                    out.append(dict(name=f"graph/{dname}/{tag}", kind=f"graphs ({dname})",
                                    X=np.arange(N, dtype=float)[:, None], labels=[y.copy()],
                                    noise=False, metric=dname, D=D))
    return out

def triangle_violation_rate(D, n_triples=20000, seed=0):
    rng = np.random.RandomState(seed); n = len(D)
    i, j, k = rng.randint(n, size=(3, n_triples))
    ok = (i != j) & (j != k) & (i != k); i, j, k = i[ok], j[ok], k[ok]
    return float((D[i, k] > D[i, j] + D[j, k] + 1e-12).mean())

# ============================================================================ helpers
def prun(ds, algos, a, R):
    """B.run in parallel over datasets (joblib). Timing columns are only comparable when
    n_jobs = 1 (used for the main experiment)."""
    if a.n_jobs == 1 or len(ds) == 1:
        return B.run(ds, algos, R=R, frac=a.frac, max_n=a.max_n)
    from joblib import Parallel, delayed
    parts = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(B.run)([d], algos, R, a.frac, a.max_n) for d in ds)
    return pd.concat(parts, ignore_index=True)

def pmap(fun, ds, a):
    if a.n_jobs == 1:
        return [fun(d) for d in ds]
    from joblib import Parallel, delayed
    return Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(fun)(d) for d in ds)

def save(df, a, exp, name):
    d = os.path.join(a.out, exp); os.makedirs(d, exist_ok=True)
    df.to_csv(os.path.join(d, name), index=False); print(f"  -> {os.path.join(d, name)}")

def subsamples(ds, R, frac, max_n, seed=0):
    strat = ds["labels"][0]; n_use = min(int(frac * len(strat)), max_n)
    try:
        return [i for i, _ in StratifiedShuffleSplit(R, train_size=n_use, random_state=seed).split(ds["X"], strat)]
    except ValueError:
        rs = np.random.RandomState(seed); return [rs.choice(len(strat), n_use, replace=False) for _ in range(R)]

def prepare(ds, idx):
    labs = [l[idx] for l in ds["labels"]]
    if ds["D"] is not None:
        X = ds["X"][idx]; D = ds["D"][np.ix_(idx, idx)]
    else:
        X = ds["X"][idx]; X = X[:, X.std(0) > 0]; X = StandardScaler().fit_transform(X); D = pairwise_distances(X)
    return X, D, labs

# ======================================================================= experiments
def exp_main(a):
    ds = dev_datasets(a) + heldout_cdc(a)
    A = drop_unavailable(keep({**proposed(backend=a.backend), **hierarchical_refs(), **flat_refs()}))
    df = B.run(ds, A, R=a.R, frac=a.frac, max_n=a.max_n)          # serial: run times are reported
    save(df, a, "main", "main_raw.csv")
    tab = B.dataset_table(ds); save(tab, a, "main", "datasets_table.csv")
    rows = []                                                       # preprocessing report
    for fn in sorted(glob.glob(os.path.join(a.uci_cache, "*.csv"))):
        df0 = pd.read_csv(fn); F = df0.iloc[:, :-1]; cat = F.select_dtypes(exclude="number")
        dfc = df0.dropna(); Fc = dfc.iloc[:, :-1]
        n_oh = sum(Fc[c].nunique() for c in cat.columns)
        rows.append(dict(dataset=os.path.basename(fn)[:-4], rows_raw=len(df0), rows_missing_removed=len(df0) - len(dfc),
                         numeric_cols=F.shape[1] - cat.shape[1], categorical_cols=cat.shape[1],
                         features_after_one_hot=(F.shape[1] - cat.shape[1]) + n_oh))
    if rows:
        save(pd.DataFrame(rows), a, "main", "uci_preprocessing.csv")

def grid_configs():
    C = []
    for seeds in ("trimmed", "geodesic"):
        for order in ("recent", "dynamic", "seed"):
            for m in (1, 3, 5, 10, 20, 50, "p0.01", "p0.05"):
                C.append(dict(seeds=seeds, order=order, m=m, tau=0.05, q=5, leaf="size"))
        for tau in (0.0, 0.01, 0.05, 0.10):
            for q in (3, 5, 10):
                if (tau, q) != (0.05, 5):
                    C.append(dict(seeds=seeds, order="recent", m=10, tau=tau, q=q, leaf="size"))
        for leaf in ("diameter", "sse"):
            C.append(dict(seeds=seeds, order="recent", m=10, tau=0.05, q=5, leaf=leaf))
    return C

def cfg_name(c):
    return f"seeds={c['seeds']}|order={c['order']}|m={c['m']}|tau={c['tau']}|q={c['q']}|leaf={c['leaf']}"

def exp_grid(a):
    ds = dev_datasets(a) + heldout_cdc(a); A = {}
    for c in grid_configs():
        A[cfg_name(c)] = ((lambda c_: lambda X, D, k, r: divisive_tree(
            D, k, lambda Xs, Ds, rng: general_split(Ds, c_["m"], c_["order"], c_["seeds"], "groupwise",
                                                   c_["tau"], c_["q"], rng), c_["leaf"], seed=r)[0][-1])(c), False)
    df = prun(ds, keep(A), a, a.R_small)
    save(df, a, "grid", "grid_raw.csv")

def exp_ablation(a):
    ds = dev_datasets(a) + heldout_cdc(a); A = {}
    for base in ("trimmed", "geodesic"):
        variants = [dict(), dict(seeds="untrimmed"), dict(seeds="medoid"), dict(seeds="random"),
                    dict(seeds="geodesic" if base == "trimmed" else "trimmed"),
                    dict(assign="pooled_vote"), dict(assign="whole_group"), dict(assign="nearest_seed"),
                    dict(order="dynamic"), dict(order="seed")]
        for v in variants:
            c = dict(seeds=base, order="recent", assign="groupwise"); c.update(v)
            nm = f"base={base}|" + ("default" if not v else ",".join(f"{k}={x}" for k, x in v.items()))
            A[nm] = ((lambda c_: lambda X, D, k, r: divisive_tree(
                D, k, lambda Xs, Ds, rng: general_split(Ds, 10, c_["order"], c_["seeds"], c_["assign"], rng=rng),
                "size", seed=r)[0][-1])(c), False)
    df = prun(ds, keep(A), a, a.R_small)
    save(df, a, "ablation", "ablation_raw.csv")

def exp_leaf(a):
    ds = dev_datasets(a); A = {}
    spl = {"DIANA": (B.split_diana, False), "Bisecting k-means": (B.split_kmeans, True),
           "Divisive 2-medoids": (B.split_kmedoids, False), "Divisive Ward": (split_ward_D, False),
           "Divisive GMM": (B.split_gmm, True), "PDDP": (B.split_pddp, True),
           E_NAME: (lambda Xs, Ds, rng: MD.mnn_split(Ds, 10, backend=a.backend), False),
           G_NAME: (lambda Xs, Ds, rng: MD.mnn_split(Ds, 10, backend=a.backend, seeds="geodesic"), False)}
    for leaf in ("size", "diameter"):
        for nm, (f, feat) in spl.items():
            A[f"{nm}|leaf={leaf}"] = ((lambda f_, l_: lambda X, D, k, r: divisive_tree(
                D, k, f_, l_, X=X, seed=r)[0][-1])(f, leaf), feat)
    df = prun(ds, keep(A), a, a.R_small)
    save(df, a, "leaf", "leaf_raw.csv")

def exp_budgets(a):
    ds = dev_datasets(a); A = {}
    for n_init in (1, 3, 5, 10, 20):
        A[f"Bisecting k-means|n_init={n_init}"] = ((lambda n_: lambda X, D, k, r: B.divisive(X, D, k, kmeans_split_n(n_), seed=r))(n_init), True)
        A[f"Divisive 2-medoids|n_init={n_init}"] = ((lambda n_: lambda X, D, k, r: B.divisive(X, D, k, kmedoids_split_n(n_), seed=r))(n_init), False)
        A[f"Divisive GMM|n_init={n_init}"] = ((lambda n_: lambda X, D, k, r: B.divisive(X, D, k, gmm_split_n(n_), seed=r))(n_init), True)
    for g in (0.1, 0.3, 0.5, 0.7, 1.0):
        A[f"Genie|g={g}"] = ((lambda g_: lambda X, D, k, r: genie(k, g_, D=D))(g), False)
    A = drop_unavailable(A)
    df = prun(ds, A, a, a.R_small)
    save(df, a, "budgets", "budgets_raw.csv")

def hierarchy_levels(name, X, D, Kmax, r, backend):
    if name in (E_NAME, G_NAME):
        mdl = MNNDivisive(Kmax, metric="precomputed", seeds="trimmed" if name == E_NAME else "geodesic",
                          backend=backend).fit(D)
        lv = [mdl.labels_at(k) for k in range(1, len(mdl.splits_) + 2)]
        return lv, [s["size"] for s in mdl.splits_info_]
    if name in ("Average linkage", "Complete linkage", "Single linkage", "Ward linkage"):
        Z = linkage(squareform(D, checks=False), method=name.split()[0].lower())
        return [fcluster(Z, k, "maxclust") - 1 for k in range(1, Kmax + 1)], None
    if name == "Genie":
        return [np.zeros(len(D), int)] + [genie(k, 0.3, D=D) for k in range(2, Kmax + 1)], None
    if name == "Lumbermark":
        return [np.zeros(len(D), int)] + [lumbermark_fit(k, X) for k in range(2, Kmax + 1)], None
    spl = {"DIANA": (B.split_diana, "diameter"), "Bisecting k-means": (B.split_kmeans, "size"),
           "Divisive 2-medoids": (B.split_kmedoids, "size"), "Divisive Ward": (split_ward_D, "size"),
           "Divisive GMM": (B.split_gmm, "size"), "PDDP": (B.split_pddp, "size")}[name]
    return divisive_tree(D, Kmax, spl[0], spl[1], X=X, seed=r)

def exp_hierarchy(a):
    ds = dev_datasets(a) + heldout_cdc(a)
    names = [E_NAME, G_NAME, "Genie", "Ward linkage", "Average linkage", "Complete linkage", "Single linkage",
             "DIANA", "Bisecting k-means", "Divisive 2-medoids", "Divisive Ward", "Divisive GMM", "PDDP",
             "Lumbermark"]
    if not _has("genieclust"):
        names.remove("Genie")
    if not _has("lumbermark"):
        names.remove("Lumbermark")
    names = list(keep(dict.fromkeys(names)))
    def one(d):
        rows = []
        K = B._k_of(d["labels"][0], d["noise"]); Kmax = min(max(2 * K, K + 5), K + 20)
        for r, idx in enumerate(subsamples(d, a.R_small, a.frac, a.max_n)):
            X, D, labs = prepare(d, idx)
            for nm in names:
                t = time.perf_counter()
                lv, sizes = hierarchy_levels(nm, X, D, Kmax, r, a.backend)
                el = time.perf_counter() - t
                aris = [B._score(l, labs, d["noise"]) for l in lv]
                sils = [silhouette_score(D, l, metric="precomputed") if 1 < len(np.unique(l)) < len(l) else np.nan
                        for l in lv]
                kh = int(np.nanargmax(sils[1:]) + 2) if np.isfinite(sils[1:]).any() else 2
                rows.append(dict(dataset=d["name"], kind=d["kind"], rep=r, method=nm, K=K, Kmax=len(lv),
                                 ARI_at_K=aris[K - 1] if len(aris) >= K else np.nan,
                                 mean_ARI_2_to_K=np.mean(aris[1:K]) if K >= 2 else np.nan,
                                 best_cut_ARI=np.max(aris[1:]), best_cut_k=int(np.argmax(aris[1:]) + 2),
                                 K_hat=kh, ARI_at_K_hat=aris[kh - 1],
                                 ARI_curve=json.dumps([round(x, 4) for x in aris]),
                                 split_balance=(np.sum(np.square(sizes)) / len(D) ** 2) if sizes else np.nan,
                                 time=el))
        print(f"  done {d['name']}")
        return rows
    rows = [r for part in pmap(one, ds, a) for r in part]
    save(pd.DataFrame(rows), a, "hierarchy", "hierarchy_raw.csv")

def exp_stability(a):
    ds = dev_datasets(a) + heldout_cdc(a)
    det = {"Genie": lambda D, k: genie(k, 0.3, D=D), "Average linkage": lambda D, k: agglo_D(D, k, "average"),
           "Ward linkage": lambda D, k: agglo_D(D, k, "ward"),
           "DIANA": lambda D, k: divisive_tree(D, k, B.split_diana, "diameter", seed=0)[0][-1],
           "Divisive 2-medoids": lambda D, k: divisive_tree(D, k, B.split_kmedoids, "size", seed=0)[0][-1]}
    det = {k: v for k, v in det.items() if k != "Genie" or _has("genieclust")}
    def one(d):
        rows, rob = [], []
        K = B._k_of(d["labels"][0], d["noise"]); subs = subsamples(d, a.R, a.frac, a.max_n)
        for variant, seeds in ((E_NAME, "trimmed"), (G_NAME, "geodesic")):
            if variant not in keep({variant: 0}):
                continue
            first, seedset = [], []
            for idx in subs:
                X, D, labs = prepare(d, idx)
                mdl = MNNDivisive(K, metric="precomputed", seeds=seeds, backend=a.backend).fit(D)
                if not mdl.splits_info_:
                    continue
                s0, s1 = mdl.splits_info_[0]["seeds"]; seedset.append({int(idx[s0]), int(idx[s1])})
                lab1 = mdl.labels_at(2); first.append(dict(zip(idx.tolist(), lab1.tolist())))
            same_seeds, f_ari = [], []
            for i in range(len(first)):
                for j in range(i + 1, len(first)):
                    if seedset[i] <= set(first[j]) and seedset[j] <= set(first[i]):   # both pairs available in both
                        same_seeds.append(seedset[i] == seedset[j])
                    common = sorted(set(first[i]) & set(first[j]))
                    f_ari.append(adjusted_rand_score([first[i][c] for c in common], [first[j][c] for c in common]))
            rows.append(dict(dataset=d["name"], kind=d["kind"], method=variant,
                             seed_pair_unchanged=np.mean(same_seeds) if same_seeds else np.nan,
                             first_split_ARI_mean=np.mean(f_ari) if f_ari else np.nan,
                             first_split_ARI_min=np.min(f_ari) if f_ari else np.nan))
        # robustness on the first 3 subsamples
        for r, idx in enumerate(subs[:3]):
            X, D, labs = prepare(d, idx); rng = np.random.RandomState(100 + r); n = len(D)
            meths = {E_NAME: lambda D_, k: MNNDivisive(k, metric="precomputed", backend=a.backend).fit_predict(D_),
                     G_NAME: lambda D_, k: MNNDivisive(k, metric="precomputed", seeds="geodesic",
                                                       backend=a.backend).fit_predict(D_), **det}
            for nm, f in keep(meths).items():
                base = f(D, K); base_ari = B._score(base, labs, d["noise"])
                res = dict(dataset=d["name"], kind=d["kind"], rep=r, method=nm, ARI=base_ari)
                aris = []
                for t in range(3):                                         # input permutations
                    p = rng.permutation(n); lp = f(D[np.ix_(p, p)], K); inv = np.argsort(p)
                    aris.append(adjusted_rand_score(base, lp[inv]))
                res["perm_ARI_to_base"] = np.mean(aris)
                for eps in (0.01, 0.05):                                   # multiplicative noise on D
                    N = 1 + eps * rng.randn(n, n); N = (N + N.T) / 2; Dp = np.maximum(D * N, 0); np.fill_diagonal(Dp, 0)
                    lp = f(Dp, K); res[f"noise{eps}_ARI_to_base"] = adjusted_rand_score(base, lp)
                    res[f"noise{eps}_ARI"] = B._score(lp, labs, d["noise"])
                dup = rng.choice(n, max(1, n // 20), replace=False)        # 5 % duplicated objects
                ix = np.r_[np.arange(n), dup]; lp = f(D[np.ix_(ix, ix)], K)[:n]
                res["dup5_ARI_to_base"] = adjusted_rand_score(base, lp); res["dup5_ARI"] = B._score(lp, labs, d["noise"])
                no = max(1, n // 50)                                       # 2 % outliers
                if d["D"] is None and X.shape[1] > 0:
                    lo, hi = X.min(0), X.max(0); span = hi - lo
                    O = lo - 0.5 * span + 2 * span * rng.rand(no, X.shape[1]); Xo = np.vstack([X, O])
                    lp = f(pairwise_distances(Xo), K)[:n]
                    res["out2_ARI_to_base"] = adjusted_rand_score(base, lp); res["out2_ARI"] = B._score(lp, labs, d["noise"])
                rob.append(res)
        print(f"  done {d['name']}")
        return rows, rob
    res = pmap(one, ds, a)
    rows = [r for p in res for r in p[0]]; rob = [r for p in res for r in p[1]]
    save(pd.DataFrame(rows), a, "stability", "subsample_stability.csv")
    save(pd.DataFrame(rob), a, "stability", "robustness.csv")

def _has(mod):
    try:
        __import__(mod); return True
    except ImportError:
        return False

def exp_scalability(a):
    from sklearn.datasets import make_blobs
    base = dict(n=4000, d=10, K=5, m=10, imb="balanced")
    grid = [dict(base)]
    for n in (1000, 2000, 8000, 16000): grid.append({**base, "n": n})
    for d_ in (2, 50): grid.append({**base, "d": d_})
    for K in (2, 10, 20): grid.append({**base, "K": K})
    for m in (3, 30): grid.append({**base, "m": m})
    grid.append({**base, "imb": "imbalanced"})
    meths = {E_NAME: lambda D, c: MNNDivisive(c["K"], m=c["m"], metric="precomputed", backend=a.backend).fit(D),
             G_NAME: lambda D, c: MNNDivisive(c["K"], m=c["m"], metric="precomputed", seeds="geodesic", backend=a.backend).fit(D),
             "DIANA": lambda D, c: divisive_tree(D, c["K"], B.split_diana, "diameter")[0][-1],
             "Divisive 2-medoids": lambda D, c: divisive_tree(D, c["K"], B.split_kmedoids, "size")[0][-1],
             "Average linkage": lambda D, c: agglo_D(D, c["K"], "average"),
             "Ward linkage": lambda D, c: agglo_D(D, c["K"], "ward")}
    if _has("genieclust"):
        meths["Genie"] = lambda D, c: genie(c["K"], 0.3, D=D)
    meths = keep(meths)
    if a.backend != "numpy" and MD._HAS_NUMBA:
        MNNDivisive(2, metric="precomputed").fit(pairwise_distances(np.random.rand(30, 2)))
    rows = []
    for c in grid:
        if c["n"] > a.scal_max_n:
            continue
        w = np.ones(c["K"]) if c["imb"] == "balanced" else np.geomspace(1, 10, c["K"])
        sizes = np.maximum(5, np.round(c["n"] * w / w.sum()).astype(int))
        X, y = make_blobs(sizes.tolist(), n_features=c["d"], cluster_std=1.0, center_box=(-8, 8), random_state=0)
        X = StandardScaler().fit_transform(X)
        for nm, f in meths.items():
            if nm in ("Divisive 2-medoids",) and c["n"] > 8000:
                continue
            t0 = time.perf_counter()                                   # timing pass (no tracing)
            D = pairwise_distances(X); t1 = time.perf_counter()
            out = f(D, c); t2 = time.perf_counter()
            del D
            tracemalloc.start()                                         # separate memory pass
            D = pairwise_distances(X); f(D, c)
            peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop(); del D
            bal = np.nan
            if isinstance(out, MNNDivisive):
                bal = sum(s["size"] ** 2 for s in out.splits_info_) / c["n"] ** 2
            rows.append(dict(**c, method=nm, time_D=t1 - t0, time_cluster=t2 - t1, time_total=t2 - t0,
                             peak_MB=peak / 2 ** 20, split_balance=bal))
            print(f"  {c} {nm}: {t2 - t1:.2f}s")
    save(pd.DataFrame(rows), a, "scalability", "scalability_raw.csv")

def exp_noneuclid(a):
    ds = []
    if a.ucr_root:
        ds += ucr_datasets(a.ucr_root, UCR_LIST, max_n=a.ne_max_n)
    else:
        print("  [info] --ucr_root not given: time-series sets skipped")
    ds += string_datasets(max_n=a.ne_max_n) + graph_datasets()
    ds = _filter(ds, a)
    tri = pd.DataFrame([dict(dataset=d["name"], kind=d["kind"], n=len(d["D"]),
                             triangle_violation=triangle_violation_rate(d["D"]),
                             distinct_values=int(len(np.unique(d["D"][np.triu_indices(len(d["D"]), 1)])))) for d in ds])
    save(tri, a, "noneuclid", "noneuclid_datasets.csv")
    A = drop_unavailable(keep({**proposed(backend=a.backend), **hierarchical_refs(distance_only=True),
                          **flat_refs(distance_only=True)}))
    df = prun(ds, A, a, a.R)
    save(df, a, "noneuclid", "noneuclid_raw.csv")

# ================================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, choices=["main", "grid", "ablation", "leaf", "budgets", "hierarchy",
                                                     "stability", "scalability", "noneuclid", "all"])
    ap.add_argument("--gb_root", default="clustering-data-v1")
    ap.add_argument("--uci_cache", default="uci_cache")
    ap.add_argument("--uci_names", nargs="*", default=None)
    ap.add_argument("--ucr_root", default=None)
    ap.add_argument("--R", type=int, default=10)
    ap.add_argument("--R_small", type=int, default=5, help="replicates for grid/ablation/leaf/budgets/hierarchy")
    ap.add_argument("--frac", type=float, default=0.8)
    ap.add_argument("--max_n", type=int, default=2000)
    ap.add_argument("--ne_max_n", type=int, default=1000, help="cap before computing DTW/edit matrices")
    ap.add_argument("--scal_max_n", type=int, default=16000)
    ap.add_argument("--backend", default="auto", choices=["auto", "numba", "numpy"])
    ap.add_argument("--n_jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                    help="parallel workers over datasets (main always runs serially for timing)")
    ap.add_argument("--out", default="rev_out")
    ap.add_argument("--only", default=None, help="regex on dataset names (testing)")
    ap.add_argument("--methods", default=None, help="regex on method/configuration names (re-run a subset)")
    a = ap.parse_args()
    global METHOD_RE
    METHOD_RE = a.methods
    os.makedirs(a.out, exist_ok=True)
    exps = ["main", "noneuclid", "grid", "ablation", "leaf", "budgets", "hierarchy", "stability", "scalability"] \
        if a.exp == "all" else [a.exp]
    for e in exps:
        t = time.time(); print(f"=== {e} ===")
        globals()[f"exp_{e}"](a)
        print(f"=== {e} finished in {(time.time() - t) / 60:.1f} min ===")

if __name__ == "__main__":
    main()
