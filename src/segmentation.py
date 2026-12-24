"""Customer segmentation: RFM features, k-means (from scratch) and silhouette-based choice of k."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def rfm_table(df: pd.DataFrame, snapshot: pd.Timestamp | None = None) -> pd.DataFrame:
    """Recency (days since last order), Frequency (orders), Monetary (total sales) per customer."""
    if snapshot is None:
        snapshot = df["Order Date"].max() + pd.Timedelta(days=1)
    g = df.groupby("Customer ID")
    return pd.DataFrame({
        "recency": (snapshot - g["Order Date"].max()).dt.days,
        "frequency": g["Order ID"].nunique(),
        "monetary": g["Sales"].sum(),
    })


def prepare_features(rfm: pd.DataFrame) -> np.ndarray:
    """log1p against the long right tails, then z-score so each feature weighs the same."""
    x = np.log1p(rfm[["recency", "frequency", "monetary"]].to_numpy(dtype=float))
    return (x - x.mean(axis=0)) / x.std(axis=0)


def rfm_scores(rfm: pd.DataFrame) -> pd.DataFrame:
    """Classic rule-based RFM: quintile score 1-5 per dimension (5 = best)."""
    def quintile(s: pd.Series, reverse: bool = False) -> pd.Series:
        ranks = s.rank(method="first", ascending=not reverse)
        return pd.qcut(ranks, 5, labels=[1, 2, 3, 4, 5]).astype(int)

    out = pd.DataFrame(index=rfm.index)
    out["R"] = quintile(rfm["recency"], reverse=True)   # recent = high score
    out["F"] = quintile(rfm["frequency"])
    out["M"] = quintile(rfm["monetary"])
    out["RFM"] = out["R"] * 100 + out["F"] * 10 + out["M"]
    return out


@dataclass
class KMeansResult:
    labels: np.ndarray
    centers: np.ndarray
    inertia: float
    n_iter: int


def _kmeans_pp_init(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++: next center drawn with probability proportional to squared distance."""
    centers = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d2 = np.min(((x[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        centers.append(x[rng.choice(len(x), p=d2 / d2.sum())])
    return np.array(centers)


def kmeans(x: np.ndarray, k: int, n_init: int = 10, max_iter: int = 300, tol: float = 1e-6,
           seed: int = 0) -> KMeansResult:
    """Lloyd's algorithm with k-means++ init; keeps the run with the lowest inertia."""
    rng = np.random.default_rng(seed)
    best: KMeansResult | None = None
    for _ in range(n_init):
        centers = _kmeans_pp_init(x, k, rng)
        for it in range(1, max_iter + 1):
            d2 = ((x[:, None, :] - centers[None]) ** 2).sum(-1)
            labels = d2.argmin(axis=1)
            new = np.array([x[labels == j].mean(axis=0) if np.any(labels == j) else centers[j]
                            for j in range(k)])
            shift = np.abs(new - centers).max()
            centers = new
            if shift < tol:
                break
        inertia = float(((x - centers[labels]) ** 2).sum())
        if best is None or inertia < best.inertia:
            best = KMeansResult(labels, centers, inertia, it)
    return _relabel(best)


def _relabel(result: KMeansResult) -> KMeansResult:
    """Stable cluster ids: 0 = largest cluster."""
    sizes = np.bincount(result.labels, minlength=len(result.centers))
    order = np.argsort(-sizes, kind="stable")
    mapping = np.empty_like(order)
    mapping[order] = np.arange(len(order))
    return KMeansResult(mapping[result.labels], result.centers[order], result.inertia, result.n_iter)


def silhouette(x: np.ndarray, labels: np.ndarray, chunk: int = 512) -> float:
    """Mean silhouette s = (b - a) / max(a, b) over all points (exact, O(n^2) time).

    Distances are computed by row blocks so memory stays O(chunk * n) for large datasets.
    """
    clusters, inverse = np.unique(labels, return_inverse=True)
    if len(clusters) < 2:
        return 0.0
    onehot = np.eye(len(clusters))[inverse]           # n x c
    sizes = onehot.sum(axis=0)
    scores = np.zeros(len(x))
    for start in range(0, len(x), chunk):
        block = x[start:start + chunk]
        d = np.sqrt(np.maximum(((block[:, None, :] - x[None]) ** 2).sum(-1), 0.0))
        sums = d @ onehot                               # chunk x c: distance sums per cluster
        own = inverse[start:start + chunk]
        rows = np.arange(len(block))
        own_size = sizes[own]
        a = np.where(own_size > 1, sums[rows, own] / np.maximum(own_size - 1, 1), 0.0)
        means = sums / sizes
        means[rows, own] = np.inf
        b = means.min(axis=1)
        s = np.where(own_size > 1, (b - a) / np.maximum(a, b), 0.0)
        scores[start:start + chunk] = s
    return float(scores.mean())


def choose_k(x: np.ndarray, k_values=range(2, 9), seed: int = 0) -> pd.DataFrame:
    rows = []
    for k in k_values:
        res = kmeans(x, k, seed=seed)
        rows.append({"k": k, "inertia": res.inertia, "silhouette": silhouette(x, res.labels)})
    return pd.DataFrame(rows)


def profile(rfm: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Size, medians and revenue share per segment."""
    data = rfm.assign(segment=labels)
    g = data.groupby("segment")
    out = pd.DataFrame({
        "customers": g.size(),
        "share_customers": g.size() / len(data),
        "recency_median": g["recency"].median(),
        "frequency_median": g["frequency"].median(),
        "monetary_median": g["monetary"].median(),
        "revenue_share": g["monetary"].sum() / data["monetary"].sum(),
    })
    return out


def adjusted_rand_index(a: np.ndarray, b: np.ndarray) -> float:
    """Agreement between two partitions, corrected for chance (1 = identical, ~0 = random)."""
    a = pd.factorize(pd.Series(a))[0]
    b = pd.factorize(pd.Series(b))[0]
    table = np.zeros((a.max() + 1, b.max() + 1), dtype=np.int64)
    np.add.at(table, (a, b), 1)

    def comb2(v):
        return v * (v - 1) / 2

    index = comb2(table).sum()
    rows, cols = comb2(table.sum(1)).sum(), comb2(table.sum(0)).sum()
    expected = rows * cols / comb2(len(a))
    maximum = (rows + cols) / 2
    return float((index - expected) / (maximum - expected)) if maximum != expected else 1.0


def name_segments(prof: pd.DataFrame) -> dict:
    """Business names from the profile: best spenders, most recent, most lapsed, the rest."""
    names = {}
    remaining = list(prof.index)
    for label, column, pick in [("Champions", "monetary_median", "max"),
                                ("Lost / low value", "recency_median", "max"),
                                ("Recent active", "recency_median", "min")]:
        if not remaining:
            break
        sub = prof.loc[remaining, column]
        seg = sub.idxmax() if pick == "max" else sub.idxmin()
        names[int(seg)] = label
        remaining.remove(seg)
    for seg in remaining:
        names[int(seg)] = "Fading" if len(remaining) == 1 else f"Segment {seg}"
    return names
