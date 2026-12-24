"""Customer segmentation (RFM + k-means) on Superstore customers: reports and figures.

Usage: python src/run_segmentation.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import basket  # noqa: E402
import segmentation as seg  # noqa: E402
from run_basket import AXIS, BLUE, GRID, INK, INK_2, _clean  # noqa: E402  (shared style)

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
K = 4
SEED = 0
ORDER = ["Champions", "Recent active", "Fading", "Lost / low value"]
LIGHT_GRAY = "#d9d9d9"

ACTIONS = {
    "Champions": "Loyalty programme, early access, account manager for the biggest accounts",
    "Recent active": "Onboarding to a second category, cross-sell popular add-ons, ask for reviews",
    "Fading": "Win-back campaign before they lapse: reminder + time-limited offer",
    "Lost / low value": "Low-cost reactivation e-mail only; do not spend sales time",
}


def plot_choose_k(scores: pd.DataFrame, path: Path, k: int = K,
                  title: str = "Choosing k: silhouette is flat from k = 3 to 5 – k = 4 kept for actionable segments") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, column, title in [(axes[0], "inertia", "Elbow: within-cluster inertia"),
                              (axes[1], "silhouette", "Silhouette (higher = better separated)")]:
        ax.plot(scores.k, scores[column], color=BLUE, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=2)
        chosen = scores[scores.k == k].iloc[0]
        ax.annotate(f"k = {k}", (k, chosen[column]), textcoords="offset points", xytext=(8, 8),
                    color=INK, fontsize=9)
        ax.set_xticks(scores.k)
        ax.set_xlabel("number of clusters k")
        ax.set_title(title, fontsize=11)
        _clean(ax, "y")
    fig.suptitle(title,
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_profiles(prof: pd.DataFrame, path: Path, title: str = "Segment profiles (RFM + k-means, k = 4)",
                  currency: str = "$") -> None:
    panels = [("recency_median", "Median recency (days)", "{:.0f}"),
              ("frequency_median", "Median orders", "{:.0f}"),
              ("monetary_median", f"Median total sales ({currency})", "{:,.0f}"),
              ("revenue_share", "Share of revenue", "{:.0%}")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    labels = [f"{n}\n({c} customers)" for n, c in zip(prof.index, prof.customers)]
    for ax, (column, panel_title, fmt) in zip(axes, panels):
        values = prof[column].values
        ax.barh(labels, values, color=BLUE, height=0.65, edgecolor="white", linewidth=2)
        for y, v in enumerate(values):
            ax.text(v, y, " " + fmt.format(v), va="center", fontsize=8.5, color=INK_2)
        ax.set_xlim(0, values.max() * 1.35)
        ax.set_title(panel_title, fontsize=10)
        ax.invert_yaxis() if ax is axes[0] else None
        ax.tick_params(axis="x", labelsize=8)
        _clean(ax)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_scatter(rfm: pd.DataFrame, names: pd.Series, path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharex=True, sharey=True)
    for ax, name in zip(axes, ORDER):
        mask = (names == name).values
        ax.scatter(rfm.recency[~mask], rfm.monetary[~mask], s=10, color=LIGHT_GRAY, linewidths=0)
        ax.scatter(rfm.recency[mask], rfm.monetary[mask], s=16, color=BLUE,
                   edgecolors="white", linewidths=0.6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{name} ({mask.sum()})", fontsize=10)
        ax.set_xlabel("recency (days, log)")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("total sales ($, log)")
    fig.suptitle("Each segment (blue) against all customers (gray)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = basket.load_data()
    rfm = seg.rfm_table(df)
    x = seg.prepare_features(rfm)

    scores = seg.choose_k(x, seed=SEED)
    result = seg.kmeans(x, K, seed=SEED)
    prof = seg.profile(rfm, result.labels)
    mapping = seg.name_segments(prof)
    prof = prof.rename(index=mapping).loc[ORDER]
    prof["action"] = [ACTIONS[n] for n in prof.index]
    names = pd.Series(result.labels, index=rfm.index).map(mapping)

    stability = [seg.adjusted_rand_index(result.labels, seg.kmeans(x, K, seed=s).labels)
                 for s in range(1, 6)]
    scores_rfm = seg.rfm_scores(rfm)

    customers = rfm.join(scores_rfm).assign(segment=names)
    customers.to_csv(REPORTS / "customer_segments.csv")
    prof.round(4).to_csv(REPORTS / "segment_profiles.csv")
    scores.round(4).to_csv(REPORTS / "choose_k.csv", index=False)
    pd.crosstab(names.rename("segment"), scores_rfm["R"].rename("R_score")).loc[ORDER].to_csv(REPORTS / "segments_vs_rfm_recency_score.csv")

    plot_choose_k(scores, FIGURES / "choose_k.png")
    plot_profiles(prof, FIGURES / "segment_profiles.png")
    plot_scatter(rfm, names, FIGURES / "segment_scatter.png")

    print(scores.round(3).to_string(index=False))
    print(f"\nk = {K}, silhouette {scores.set_index('k').silhouette[K]:.3f}, "
          f"stability ARI over 5 seeds: min {min(stability):.3f}, mean {np.mean(stability):.3f}")
    print(prof.drop(columns="action").round(3).to_string())


if __name__ == "__main__":
    main()
