"""Comparison of the clinical measure between NICF clusters.

Two clusters: Mann-Whitney U. More than two: Kruskal-Wallis."""
from __future__ import annotations

import numpy as np
from scipy.stats import kruskal, mannwhitneyu


def compare_clusters(labels, clinical):
    """Two-sided Mann-Whitney U (2 clusters) or Kruskal-Wallis (more than 2) of the clinical measure.

    Returns dict(rows=[row]); rows is empty with fewer than 2 clusters. The row holds test, clusters
    (1-based), n and medians (one value per cluster, in order), then U, p and the rank-biserial
    correlation r_rb = 2U/(n_a n_b) - 1, or H, df and p.
    """
    labels = np.asarray(labels)
    y = np.asarray(clinical, dtype=float)
    ok = np.isfinite(y)
    labels, y = labels[ok], y[ok]
    groups = sorted(np.unique(labels).tolist())
    if len(groups) < 2:
        return {"rows": []}
    samples = [y[labels == g] for g in groups]
    row = dict(test="Mann-Whitney U" if len(groups) == 2 else "Kruskal-Wallis",
               clusters=", ".join(str(g + 1) for g in groups),
               n=", ".join(str(len(s)) for s in samples),
               medians=", ".join(f"{np.median(s):.4g}" for s in samples))
    if len(groups) == 2:
        U, p = mannwhitneyu(*samples, alternative="two-sided")
        row.update(U=float(U), p=float(p), r_rb=float(2 * U / (len(samples[0]) * len(samples[1])) - 1))
    else:
        try:
            H, p = kruskal(*samples)
        except ValueError:                      # all values identical (older SciPy)
            H, p = 0.0, 1.0
        row.update(H=float(H) if np.isfinite(H) else 0.0, df=len(groups) - 1, p=float(p))
    if not np.isfinite(row["p"]):               # all values tied: no difference
        row["p"] = 1.0
    return {"rows": [row]}
