"""Analysis of the revision experiments -> summary tables (CSV) and stats.json.

    python analysis/analyse.py results/v1.2/raw results/v1.2/summary
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import studentized_range

IN = sys.argv[1] if len(sys.argv) > 1 else "results/v1.2/raw"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/v1.2/summary"; os.makedirs(OUT, exist_ok=True)
E, G = "mNN-Divisive-E", "mNN-Divisive-G"
FLAT = ["k-means", "Gaussian mixture", "k-medoids", "Spectral (10-NN graph)"]
CDC = "cdc (held-out)"
S = {}                                     # numbers quoted in the text
rng = np.random.RandomState(2026)

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); a = np.empty(len(p)); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (len(p) - i) * p[j])); a[j] = run
    return a

def friedman(M):
    N, q = M.shape
    chi, p = stats.friedmanchisquare(*[M[c].values for c in M.columns])
    qa = studentized_range.ppf(0.95, q, np.inf) / np.sqrt(2)
    return dict(N=int(N), q=int(q), chi2=float(chi), p=float(p), CD=float(qa * np.sqrt(q * (q + 1) / (6 * N))))

def boot_ci(x, f, B=10000):
    x = np.asarray(x); idx = rng.randint(0, len(x), (B, len(x)))
    v = f(x[idx], axis=1); return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

def tost(d, delta=0.05):
    """Equivalence of paired differences within +-delta: two one-sided Wilcoxon tests."""
    try:
        p1 = stats.wilcoxon(d - delta, alternative="less", zero_method="zsplit").pvalue
        p2 = stats.wilcoxon(d + delta, alternative="greater", zero_method="zsplit").pvalue
    except ValueError:
        return np.nan
    return float(max(p1, p2))

def pairwise(M, prop, refs, delta=0.05):
    rows = []
    for c in refs:
        d = (M[prop] - M[c]).values
        try:
            p = stats.wilcoxon(M[prop], M[c], zero_method="zsplit").pvalue
        except ValueError:
            p = 1.0
        rows.append(dict(reference=c, wins=int((d > 0.005).sum()), losses=int((d < -0.005).sum()),
                         ties=int((np.abs(d) <= 0.005).sum()), mean_d=d.mean(), mean_lo=boot_ci(d, np.mean)[0],
                         mean_hi=boot_ci(d, np.mean)[1], median_d=np.median(d),
                         median_lo=boot_ci(d, np.median)[0], median_hi=boot_ci(d, np.median)[1],
                         p_raw=p, p_tost=tost(d, delta)))
    T = pd.DataFrame(rows); T["p_holm"] = holm(T.p_raw); T["p_tost_holm"] = holm(T.p_tost.fillna(1))
    return T

def ranktable(M):
    R = M.rank(axis=1, ascending=False)
    mx = M.max(axis=1); isbest = M.ge(mx - 1e-9, axis=0); nbest = isbest.sum(axis=1)
    return pd.DataFrame({"mean_ARI": M.mean(), "median_ARI": M.median(), "avg_rank": R.mean(),
                         "best_any": isbest.sum(), "best_unique": isbest[nbest == 1].sum()}).sort_values("avg_rank")

# ================================================================ main (Euclidean)
d = pd.read_csv(f"{IN}/main/main_raw.csv")
kind = d.groupby("dataset").kind.first()
M_all = d.groupby(["dataset", "method"]).ARI.mean().unstack()
H = [c for c in M_all.columns if c not in FLAT]
dev_ds = kind[kind != CDC].index; cdc_ds = kind[kind == CDC].index
M = M_all.loc[dev_ds, H]; Mc = M_all.loc[cdc_ds, H]
sd = d.groupby(["dataset", "method"]).ARI.std().unstack()
sil = d.groupby(["dataset", "method"]).Silhouette.mean().unstack()
for tag, X, ds in (("dev", M, dev_ds), ("cdc", Mc, cdc_ds)):
    T = ranktable(X); T["rep_SD"] = sd.loc[ds, H].mean(); T["silhouette"] = sil.loc[ds, H].mean()
    T["time_ms_median"] = d[d.dataset.isin(ds)].groupby("method").time.median()[H] * 1000
    T.round(4).to_csv(f"{OUT}/main_{tag}_overall.csv"); S[f"fried_{tag}"] = friedman(X)
    for p in (E, G):
        pairwise(X, p, [c for c in H if c != p]).round(5).to_csv(f"{OUT}/main_{tag}_pairs_{p[-1]}.csv", index=False)
# ties pattern (R2.3, R3.5): how often several methods share the best score
mx = M.max(axis=1); nb = M.ge(mx - 1e-9, axis=0).sum(axis=1)
S["ties_best"] = dict(datasets_with_tied_best=int((nb > 1).sum()), max_tied=int(nb.max()),
                      single_best_any=int(M.ge(mx - 1e-9, axis=0)["Single linkage"].sum()),
                      single_best_unique=int((M.ge(mx - 1e-9, axis=0)["Single linkage"] & (nb == 1)).sum()))
# duplicates removed (R1.11 / R2.6 / R3.5)
Md = M.drop(index=[i for i in ["other/iris", "other/iris5"] if i in M.index])
ranktable(Md).round(4).to_csv(f"{OUT}/main_dev_nodup_overall.csv"); S["fried_dev_nodup"] = friedman(Md)
for p in (E, G):
    pairwise(Md, p, [c for c in H if c != p]).round(5).to_csv(f"{OUT}/main_dev_nodup_pairs_{p[-1]}.csv", index=False)
# family ranks
fam = {}
for f in sorted(kind.unique()):
    X = M_all.loc[kind[kind == f].index, H]; fam[f] = X.rank(axis=1, ascending=False).mean()
    fam[f + "_ARI"] = X.mean()
pd.DataFrame(fam).round(3).to_csv(f"{OUT}/main_family.csv")
S["family_n"] = kind.value_counts().to_dict()
# flat context
Tf = ranktable(M_all.loc[dev_ds]); Tf.round(4).to_csv(f"{OUT}/main_dev_with_flat.csv"); S["fried_dev_flat"] = friedman(M_all.loc[dev_ds])
# times by subsample size
d["nbin"] = pd.cut(d.n, [0, 500, 1000, 1600, 2000], labels=["<=500", "501-1000", "1001-1600", "1601-2000"])
(d[d.method.isin(H)].groupby(["method", "nbin"], observed=False).time.median().unstack() * 1000).round(2).to_csv(f"{OUT}/main_time_by_n.csv")
# E vs G
dEG = (M[G] - M[E]); S["G_vs_E_dev"] = dict(mean=float(dEG.mean()), wins=int((dEG > .005).sum()), losses=int((dEG < -.005).sum()),
                                           p=float(stats.wilcoxon(M[G], M[E], zero_method="zsplit").pvalue))
fam_eg = {f: float((M_all.loc[kind[kind == f].index, G] - M_all.loc[kind[kind == f].index, E]).mean()) for f in kind.unique()}
S["G_minus_E_by_family"] = fam_eg

# ================================================================ non-Euclidean
n = pd.read_csv(f"{IN}/noneuclid/noneuclid_raw.csv"); kn = n.groupby("dataset").kind.first()
Mn_all = n.groupby(["dataset", "method"]).ARI.mean().unstack()
Hn = [c for c in Mn_all.columns if c not in FLAT]; Mn = Mn_all[Hn]
ranktable(Mn).round(4).to_csv(f"{OUT}/ne_overall.csv"); S["fried_ne"] = friedman(Mn)
ranktable(Mn_all).round(4).to_csv(f"{OUT}/ne_overall_with_flat.csv")
for p in (E, G):
    pairwise(Mn, p, [c for c in Hn if c != p]).round(5).to_csv(f"{OUT}/ne_pairs_{p[-1]}.csv", index=False)
fk = {}
for k in sorted(kn.unique()):
    X = Mn_all.loc[kn[kn == k].index]; fk[k + "_ARI"] = X.mean(); fk[k + "_rank_hier"] = X[Hn].rank(axis=1, ascending=False).mean()
pd.DataFrame(fk).round(3).to_csv(f"{OUT}/ne_by_kind.csv")
nd = pd.read_csv(f"{IN}/noneuclid/noneuclid_datasets.csv")
nd.groupby("kind").agg(datasets=("dataset", "size"), n_min=("n", "min"), n_max=("n", "max"),
                       tri_mean=("triangle_violation", "mean"), tri_max=("triangle_violation", "max"),
                       distinct_min=("distinct_values", "min")).round(4).to_csv(f"{OUT}/ne_datasets_summary.csv")
nd.to_csv(f"{OUT}/ne_datasets.csv", index=False)
S["ne_n"] = kn.value_counts().to_dict()

# ================================================================ grid, LOFO
g = pd.read_csv(f"{IN}/grid/grid_raw.csv"); g = g[g.rep < 3]  # same three subsamples for every configuration
kg = g.groupby("dataset").kind.first()
Mg = g.groupby(["dataset", "method"]).ARI.mean().unstack()
def parse(c):
    return dict(x.split("=") for x in c.split("|"))
cfg = pd.DataFrame([dict(method=c, **parse(c)) for c in Mg.columns]).set_index("method")
gdev = kg[kg != CDC].index; gcdc = kg[kg == CDC].index
cfg["ARI_dev"] = Mg.loc[gdev].mean(); cfg["ARI_cdc"] = Mg.loc[gcdc].mean()
cfg["rank_dev"] = Mg.loc[gdev].rank(axis=1, ascending=False).mean()
cfg.round(4).to_csv(f"{OUT}/grid_all.csv")
main_grid = cfg[(cfg.tau == "0.05") & (cfg.q == "5") & (cfg.leaf == "size")]
main_grid.pivot_table(index=["seeds", "order"], columns="m", values="ARI_dev").round(3).to_csv(f"{OUT}/grid_order_m.csv")
cfg[(cfg.order == "recent") & (cfg.m == "10") & (cfg.leaf == "size")].pivot_table(index=["seeds", "tau"], columns="q", values="ARI_dev").round(3).to_csv(f"{OUT}/grid_tau_q.csv")
cfg[(cfg.order == "recent") & (cfg.m == "10") & (cfg.tau == "0.05") & (cfg.q == "5")].pivot_table(index="seeds", columns="leaf", values="ARI_dev").round(3).to_csv(f"{OUT}/grid_leaf.csv")
# the nine original configurations (seeds=trimmed, order x m in {3,5,10}) with recomputed tests
nine = [c for c in main_grid.index if parse(c)["seeds"] == "trimmed" and parse(c)["m"] in ("3", "5", "10")]
X9 = Mg.loc[gdev, nine]; S["fried_nine"] = friedman(X9)
r9 = ranktable(X9); best9 = r9.index[0]
r9["p_holm_vs_best"] = np.r_[np.nan, holm([stats.wilcoxon(X9[best9], X9[c], zero_method="zsplit").pvalue for c in r9.index[1:]])]
r9.round(4).to_csv(f"{OUT}/grid_nine.csv")
# LOFO over the 48 seeds x order x m configurations
cand = list(main_grid.index); fams = sorted(kg[kg != CDC].unique()); lofo = []
default = {"trimmed": "seeds=trimmed|order=recent|m=10|tau=0.05|q=5|leaf=size",
           "geodesic": "seeds=geodesic|order=recent|m=10|tau=0.05|q=5|leaf=size"}
for f in fams:
    tr = kg[(kg != CDC) & (kg != f)].index; te = kg[kg == f].index
    sel = Mg.loc[tr, cand].mean().idxmax()
    for ds in te:
        lofo.append(dict(dataset=ds, family=f, selected=sel, ARI_lofo=Mg.loc[ds, sel],
                         ARI_default_E=Mg.loc[ds, default["trimmed"]], ARI_default_G=Mg.loc[ds, default["geodesic"]]))
L = pd.DataFrame(lofo); L.to_csv(f"{OUT}/lofo.csv", index=False)
sel_all = Mg.loc[gdev, cand].mean().idxmax()
S["lofo"] = dict(selected_by_family=L.groupby("family").selected.first().to_dict(),
                 ARI_lofo=float(L.ARI_lofo.mean()), ARI_default_E=float(L.ARI_default_E.mean()),
                 ARI_default_G=float(L.ARI_default_G.mean()),
                 p_lofo_vs_G=float(stats.wilcoxon(L.ARI_lofo, L.ARI_default_G, zero_method="zsplit").pvalue),
                 selected_on_all_dev=sel_all, cdc_selected=float(Mg.loc[gcdc, sel_all].mean()),
                 cdc_default_E=float(Mg.loc[gcdc, default["trimmed"]].mean()),
                 cdc_default_G=float(Mg.loc[gcdc, default["geodesic"]].mean()))
# compare LOFO-selected mNN with references from the main run (same datasets; refs at their main protocol)
Lm = L.set_index("dataset").ARI_lofo
refsL = pairwise(pd.concat([Lm.rename("LOFO mNN"), M.loc[Lm.index, [c for c in H if c not in (E, G)]]], axis=1),
                 "LOFO mNN", [c for c in H if c not in (E, G)])
refsL.round(5).to_csv(f"{OUT}/lofo_vs_refs.csv", index=False)

# ================================================================ ablation, leaf, budgets
a = pd.read_csv(f"{IN}/ablation/ablation_raw.csv"); ka = a.groupby("dataset").kind.first()
Ma = a.groupby(["dataset", "method"]).ARI.mean().unstack(); rows = []
for base in ("trimmed", "geodesic"):
    dflt = f"base={base}|default"
    for c in [c for c in Ma.columns if c.startswith(f"base={base}|") and c != dflt]:
        for part, ds in (("dev", ka[ka != CDC].index), ("cdc", ka[ka == CDC].index)):
            dd = Ma.loc[ds, c] - Ma.loc[ds, dflt]
            p = stats.wilcoxon(Ma.loc[ds, c], Ma.loc[ds, dflt], zero_method="zsplit").pvalue if dd.abs().sum() > 0 else 1.0
            rows.append(dict(base=base, variant=c.split("|", 1)[1], part=part, ARI_variant=Ma.loc[ds, c].mean(),
                             ARI_default=Ma.loc[ds, dflt].mean(), delta=dd.mean(), wins=int((dd > .005).sum()),
                             losses=int((dd < -.005).sum()), p=p))
A = pd.DataFrame(rows)
for (b, p_), idx in A.groupby(["base", "part"]).groups.items():
    A.loc[idx, "p_holm"] = holm(A.loc[idx, "p"].values)
A.round(4).to_csv(f"{OUT}/ablation.csv", index=False)

l = pd.read_csv(f"{IN}/leaf/leaf_raw.csv"); Ml = l.groupby(["dataset", "method"]).ARI.mean().unstack()
rows = []
for meth in sorted(set(c.split("|")[0] for c in Ml.columns)):
    s_, dm = Ml[f"{meth}|leaf=size"], Ml[f"{meth}|leaf=diameter"]
    rows.append(dict(method=meth, ARI_size=s_.mean(), ARI_diameter=dm.mean(),
                     p=stats.wilcoxon(s_, dm, zero_method="zsplit").pvalue if (s_ - dm).abs().sum() > 0 else 1.0))
LF = pd.DataFrame(rows); LF["p_holm"] = holm(LF.p); LF.round(4).to_csv(f"{OUT}/leaf.csv", index=False)
for pol in ("size", "diameter"):
    X = Ml[[c for c in Ml.columns if c.endswith(f"leaf={pol}")]]; X.columns = [c.split("|")[0] for c in X.columns]
    ranktable(X).round(4).to_csv(f"{OUT}/leaf_rank_{pol}.csv"); S[f"fried_leaf_{pol}"] = friedman(X)

b = pd.read_csv(f"{IN}/budgets/budgets_raw.csv"); Mb = b.groupby(["dataset", "method"]).ARI.mean().unstack()
bud = pd.DataFrame([dict(method=c.split("|")[0], setting=c.split("|")[1], ARI=Mb[c].mean()) for c in Mb.columns])
bud.pivot(index="method", columns="setting", values="ARI").round(3).to_csv(f"{OUT}/budgets.csv")

# ================================================================ hierarchy
h = pd.read_csv(f"{IN}/hierarchy/hierarchy_raw.csv")
for tag, ds in (("dev", dev_ds), ("cdc", cdc_ds)):
    hh = h[h.dataset.isin(ds)]
    agg = hh.groupby(["dataset", "method"])[["ARI_at_K", "mean_ARI_2_to_K", "best_cut_ARI", "ARI_at_K_hat"]].mean()
    T = agg.groupby("method").mean()
    for col in ("mean_ARI_2_to_K", "ARI_at_K_hat"):
        X = agg[col].unstack(); T[f"rank_{col}"] = X.rank(axis=1, ascending=False).mean(); S[f"fried_h_{tag}_{col}"] = friedman(X)
    T["K_hat_exact"] = hh.assign(ok=hh.K_hat == hh.K).groupby("method").ok.mean()
    T.sort_values("rank_mean_ARI_2_to_K").round(4).to_csv(f"{OUT}/hierarchy_{tag}.csv")
bal = h[h.method.isin([E, G])].groupby("method").split_balance.describe(percentiles=[.5, .9])
bal.round(3).to_csv(f"{OUT}/split_balance.csv")

# ================================================================ stability
st = pd.read_csv(f"{IN}/stability/subsample_stability.csv")
st.groupby("method")[["seed_pair_unchanged", "first_split_ARI_mean", "first_split_ARI_min"]].describe().round(3).to_csv(f"{OUT}/stability_subsample_full.csv")
st.groupby(["method"]).agg(seed_unchanged=("seed_pair_unchanged", "mean"), first_split_mean=("first_split_ARI_mean", "mean"),
                           first_split_median=("first_split_ARI_mean", "median"),
                           share_below_0_5=("first_split_ARI_mean", lambda x: float((x < 0.5).mean()))).round(3).to_csv(f"{OUT}/stability_subsample.csv")
st.groupby(["kind", "method"]).first_split_ARI_mean.mean().unstack().round(3).to_csv(f"{OUT}/stability_by_family.csv")
r = pd.read_csv(f"{IN}/stability/robustness.csv")
cols = ["ARI", "perm_ARI_to_base", "noise0.01_ARI_to_base", "noise0.05_ARI_to_base", "dup5_ARI_to_base", "out2_ARI_to_base",
        "noise0.05_ARI", "dup5_ARI", "out2_ARI"]
r.groupby("method")[cols].mean().round(3).to_csv(f"{OUT}/robustness.csv")
S["perm_min"] = r.groupby("method").perm_ARI_to_base.min().round(4).to_dict()

# ================================================================ scalability
sc = pd.read_csv(f"{IN}/scalability/scalability_raw.csv"); sc.round(4).to_csv(f"{OUT}/scalability.csv", index=False)
base = dict(d=10, K=5, m=10, imb="balanced"); sl = {}
for meth, X in sc[(sc.d == 10) & (sc.K == 5) & (sc.m == 10) & (sc.imb == "balanced")].groupby("method"):
    if X.n.nunique() >= 3:
        sl[meth] = float(np.polyfit(np.log(X.n), np.log(X.time_cluster), 1)[0])
S["scal_slopes"] = sl

json.dump(S, open(f"{OUT}/stats.json", "w"), indent=1, default=float)
print(json.dumps(S, indent=1, default=float)[:6000])
