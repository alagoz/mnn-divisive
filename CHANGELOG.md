# Changelog

## 1.2.0 (December 2026)

- **Geodesic seeds, disconnected graphs.** When the 10-NN graph of a leaf is disconnected, a pair
  of objects in different components now gets the geodesic value
  (largest finite geodesic) + d_ij. Version 1.1.0 gave all such pairs the same value
  (twice the largest finite geodesic), so the chosen seeds could depend on the order of the
  objects. With the new rule mNN-Divisive-G is permutation equivariant like mNN-Divisive-E.
  Graphs that are connected give the same result as before.
- Tests for both seed rules, permutation equivariance (also with a disconnected graph),
  `splits_info_` and identical objects.
- Results of the revised paper in `results/v1.2/` (raw and summary); version-1.0 results moved
  to `results/v1.0/`.
- Experiment and analysis scripts: `experiments/revision_experiments.py`,
  `experiments/merge_rerun.py`, `analysis/analyse.py`.

## 1.1.0

- Second seed rule `seeds="geodesic"` (mNN-Divisive-G): density-trimmed farthest pair in the
  shortest-path distance of the symmetrised `graph_k`-nearest-neighbour graph.
- Every tie-break defined by object index (seed pair, growing order, assignment, leaf
  selection), so results do not depend on the input order for data without ties.
- Density rule and trimming quantile stated exactly in the docstring (q-th neighbour with the
  object itself excluded; type-7 quantile).
- Leaves whose objects are all identical are never split.
- New attribute `splits_info_` (size, seed ids and child sizes of every split).

## 1.0.0

- First release with the paper submission: one seed rule (density-trimmed farthest pair),
  NumPy and Numba back-ends, benchmark of 12 hierarchical algorithms on 90 datasets.
