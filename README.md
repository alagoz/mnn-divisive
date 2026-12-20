# mNN-Divisive

**Deterministic divisive hierarchical clustering by group-wise nearest-neighbour growing.**

mNN-Divisive builds a cluster hierarchy from the top down. It needs only a dissimilarity
matrix, so it works with any distance (Euclidean, Manhattan, cosine, edit distance, DTW, graph
distances, …), it has no random components, and it has one main parameter, `m`.

This repository contains the reference implementation and the benchmark code and raw results
of the paper:

> C. Alagöz, I. Eman, F. Aadil, M. Sardaraz. *mNN-Divisive: Deterministic Divisive Hierarchical
> Clustering by Group-Wise Nearest-Neighbour Growing.* Under review, *Mathematics* (MDPI), 2026.

![mNN-Divisive on two moons](docs/example.png)

---

## How it works

The algorithm repeatedly splits the largest current cluster in two until there are `K` clusters.
One split of a cluster `C`:

1. **Seeds.** Drop the 5 % of objects with the largest distance to their 5th nearest neighbour
   (likely outliers) and take the two most distant remaining objects as seeds `s0`, `s1`.
   Two variants differ only in which distance is used here:
   - **mNN-Divisive-E** (`seeds="trimmed"`, default): the given dissimilarity;
   - **mNN-Divisive-G** (`seeds="geodesic"`): the shortest-path (geodesic) distance on the
     symmetrised 10-nearest-neighbour graph, which places the seeds at the two ends of
     elongated or curved clusters.
2. **Growing order.** Repeatedly pick the unlabelled object with the smallest mean distance to
   the `m` most recently added members of either group.
3. **Assignment.** The picked object joins the group whose `m` nearest members are closer on
   average (group-wise m-nearest-neighbour rule).

`m` controls the behaviour: `m = 1` is a nearest-neighbour rule that can follow curved
clusters; large `m` compares average distances to whole groups and favours compact clusters.
The default is `m = 10`.

Properties:

- deterministic; every tie is broken by object index, so for data without ties the result does
  not depend on the order of the objects (permutation equivariance);
- invariant to rescaling the distances;
- one split of `s` objects costs `O(s²)` time (`O(s² log s)` for the geodesic seeds); the full
  matrix needs `O(n²)` memory.

The exact definition, including every tie-break, is in the docstring of
[`mnn_divisive.py`](mnn_divisive.py).

---

## Installation

```bash
git clone https://github.com/alagoz/mnn-divisive.git
cd mnn-divisive
pip install -r requirements.txt
```

The method itself is a single file, `mnn_divisive.py`, and needs only NumPy, SciPy and
scikit-learn. If [Numba](https://numba.pydata.org/) is installed, a compiled version of the inner
loop is used automatically; otherwise a vectorised NumPy version runs. Both give the same
clusters.

---

## Quick start

```python
from mnn_divisive import MNNDivisive

model = MNNDivisive(n_clusters=3, m=10).fit(X)   # X: (n_samples, n_features), Euclidean distance
model.labels_                                    # partition with 3 clusters
model.labels_at(2)                               # coarser level of the same hierarchy
model.splits_info_                               # per split: size, seed ids, child sizes

MNNDivisive(n_clusters=3, seeds="geodesic").fit_predict(X)        # mNN-Divisive-G

# any dissimilarity: pass a precomputed n x n matrix
MNNDivisive(n_clusters=3, metric="precomputed").fit_predict(D)
```

| Parameter    | Default       | Meaning |
|--------------|---------------|---------|
| `n_clusters` | 2             | number of clusters `K` (the hierarchy is built down to `K` leaves) |
| `m`          | 10            | neighbourhood size of the growing and assignment rules |
| `seeds`      | `"trimmed"`   | `"trimmed"` (mNN-Divisive-E) or `"geodesic"` (mNN-Divisive-G) |
| `graph_k`    | 10            | neighbours per object in the graph used by the geodesic seeds |
| `trim`       | 0.05          | fraction of low-density objects excluded when choosing seeds |
| `knn`        | 5             | neighbour order used to measure density for trimming |
| `metric`     | `"euclidean"` | any `sklearn.metrics.pairwise_distances` metric, or `"precomputed"` |
| `backend`    | `"auto"`      | `"numba"`, `"numpy"` or `"auto"` (Numba if installed) |

Attributes after `fit`: `labels_` (the `K`-cluster partition), `splits_` (the sequence of
splits, used by `labels_at(k)` for any `1 ≤ k ≤ K`) and `splits_info_`.

---

## Example run

```bash
python example.py
```

Output (NumPy back-end; times depend on the machine):

```
mnn_divisive 1.2.0, backend: numpy

[moons, E]  n=600  ARI=1.000  time=46 ms
[moons, G]  n=600  ARI=1.000  time=87 ms
[wine]   k=1  cluster sizes=[178]  ARI=0.000
[wine]   k=2  cluster sizes=[66, 112]  ARI=0.510
[wine]   k=3  cluster sizes=[66, 58, 54]  ARI=0.787
[wine, Manhattan distance]  ARI=0.880

figure saved to docs/example.png
```

- **moons** – two interleaved half-circles; both variants separate them exactly (ARI = 1).
- **wine** – one `fit` gives every level of the hierarchy; `labels_at(k)` reads level `k`.
- **Manhattan distance** – the same method on a user-supplied distance matrix.

---

## Benchmark results (v1.2.0)

### Euclidean data

90 development datasets (17 UCI datasets, 69 from the
[Gagolewski benchmark suite](https://github.com/gagolews/clustering-data-v1), 4 synthetic),
10 stratified subsamples each, adjusted Rand index (ARI) at the true number of clusters.
Every method that accepts a dissimilarity matrix receives the same matrix. Fourteen
hierarchical algorithms, ordered by average rank (1 = best):

| Algorithm | Avg. rank | Mean ARI | Median ARI | Median time (ms) |
|---|---|---|---|---|
| Genie | 4.12 | 0.726 | 0.784 | 2.5 |
| Lumbermark | 4.83 | 0.728 | 0.817 | 0.5 |
| Ward linkage | 5.97 | 0.537 | 0.565 | 5.3 |
| **mNN-Divisive-G** | 6.18 | 0.586 | 0.610 | 102.6 |
| Divisive Ward | 6.45 | 0.520 | 0.506 | 8.9 |
| Divisive GMM | 6.65 | 0.564 | 0.565 | 61.1 |
| **mNN-Divisive-E** | 6.72 | 0.508 | 0.549 | 19.3 |
| Bisecting k-means | 8.07 | 0.496 | 0.491 | 64.5 |
| Average linkage | 8.44 | 0.443 | 0.423 | 6.8 |
| Divisive 2-medoids | 8.45 | 0.476 | 0.502 | 41.6 |
| DIANA | 8.79 | 0.472 | 0.497 | 16.4 |
| Complete linkage | 9.39 | 0.430 | 0.397 | 6.5 |
| Single linkage | 10.30 | 0.367 | 0.185 | 3.1 |
| PDDP | 10.64 | 0.390 | 0.392 | 2.9 |

In short (Wilcoxon signed-rank tests, Holm-corrected): mNN-Divisive-G is significantly better
than mNN-Divisive-E, average, complete and single linkage, DIANA, divisive 2-medoids,
bisecting k-means and PDDP; it does not differ significantly from Ward linkage, divisive Ward
or divisive GMM; Genie and Lumbermark are significantly better than both variants. On the 12
held-out datasets of the `cdc` battery (never used during development) mNN-Divisive-G ranks
5th of 14. See the paper for the full analysis.

### Non-Euclidean data

62 datasets: 27 UCR time series (DTW), 11 DNA string sets (edit distance) and 24
stochastic-block-model graphs (hop and Jaccard distances). Eight hierarchical algorithms that
accept any dissimilarity matrix:

| Algorithm | Avg. rank | Mean ARI | Median ARI |
|---|---|---|---|
| **mNN-Divisive-G** | 3.27 | 0.501 | 0.534 |
| DIANA | 3.50 | 0.536 | 0.584 |
| Genie | 3.84 | 0.421 | 0.323 |
| **mNN-Divisive-E** | 3.90 | 0.478 | 0.449 |
| Divisive 2-medoids | 4.23 | 0.366 | 0.214 |
| Average linkage | 4.45 | 0.404 | 0.271 |
| Complete linkage | 5.60 | 0.229 | 0.040 |
| Single linkage | 7.21 | 0.105 | 0.000 |

mNN-Divisive-G is significantly better than every method here except DIANA, from which it does
not differ significantly.

### Result files

| Folder | Content |
|---|---|
| [`results/v1.2/raw/`](results/v1.2/raw) | raw output of every experiment (`main`, `noneuclid`, `grid`, `ablation`, `leaf`, `budgets`, `hierarchy`, `stability`, `scalability`) |
| [`results/v1.2/summary/`](results/v1.2/summary) | tables and tests computed from the raw files by `analysis/analyse.py`, plus `stats.json` |
| [`results/v1.0/`](results/v1.0) | results of version 1.0 (one seed rule, 12 algorithms) |

### Reproducing the benchmark

```bash
pip install -r requirements-benchmark.txt
```

Data:

- Gagolewski suite **version 1.2.0 or later** (it includes the held-out `cdc` battery):
  download and unzip https://github.com/gagolews/clustering-data-v1.
- UCI datasets: downloaded into `uci_cache/` on the first run.
- UCR time series: `UCRArchive_2018.zip` from
  https://www.cs.ucr.edu/~eamonn/time_series_data_2018/ (password on that page), unzipped.
- DNA strings: downloaded with `ucimlrepo` on the first run. Graphs: generated by the script.

Runs (each writes `rev_out/<experiment>/`; all but `main` and `scalability` run in parallel on
all cores but two, change with `--n_jobs`):

```bash
python experiments/revision_experiments.py --exp main        --gb_root clustering-data-v1
python experiments/revision_experiments.py --exp noneuclid   --ucr_root UCRArchive_2018
python experiments/revision_experiments.py --exp grid        --gb_root clustering-data-v1
python experiments/revision_experiments.py --exp ablation    --gb_root clustering-data-v1
python experiments/revision_experiments.py --exp leaf        --gb_root clustering-data-v1
python experiments/revision_experiments.py --exp budgets     --gb_root clustering-data-v1
python experiments/revision_experiments.py --exp hierarchy   --gb_root clustering-data-v1
python experiments/revision_experiments.py --exp stability   --gb_root clustering-data-v1
python experiments/revision_experiments.py --exp scalability
python analysis/analyse.py rev_out summary
```

Run `main` first and with no other programs running, because it measures run times. A quick
check (about one minute):
`python experiments/revision_experiments.py --exp main --gb_root clustering-data-v1 --only "atom|DS10|iris" --R 2 --out test_out`.

`experiments/merge_rerun.py` replaces the rows of selected methods or datasets in a results
folder with those of a re-run. The v1.2 results were produced this way after the geodesic
seed rule was corrected (see [CHANGELOG](CHANGELOG.md)). `analysis/analyse.py` on
`results/v1.2/raw` reproduces every file in `results/v1.2/summary`.

The version-1.0 benchmark is reproduced with
`python benchmark.py --source all --gb_root clustering-data-v1 --R 10 --out final_out`.

---

## Tests

```bash
python -m pytest tests
```

The tests check accuracy on simple data with both seed rules, determinism, scale invariance,
permutation equivariance (also when the neighbour graph is disconnected), nesting of the
hierarchy and (if Numba is installed) that both back-ends agree.

---

## Citation

If you use this code, please cite the paper (details will be updated on publication):

```bibtex
@article{alagoz2026mnndivisive,
  author  = {Alag{\"o}z, Celal and Eman, Isha and Aadil, Farhan and Sardaraz, Muhammad},
  title   = {{mNN-Divisive}: Deterministic Divisive Hierarchical Clustering by Group-Wise Nearest-Neighbour Growing},
  journal = {Mathematics},
  note    = {Under review},
  year    = {2026}
}
```

## License

MIT – see [LICENSE](LICENSE).
