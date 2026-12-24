"""Run the market basket analysis on Superstore orders and write CSV reports + figures.

Usage: python src/run_basket.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

import basket  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

MIN_SUPPORT = 0.01      # itemset in at least 1 % of orders (~49 orders)
MIN_CONFIDENCE = 0.20

# Reference palette (light surface): one series hue, diverging blue <-> gray <-> red, inks.
BLUE, RED, MID_GRAY = "#257de0", "#ec4647", "#efefef"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": INK_2, "ytick.color": INK_2, "figure.dpi": 130,
})


def _clean(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_item_support(transactions, path):
    n = len(transactions)
    support = (basket.apriori(transactions, 0.0, max_len=1))
    s = sorted(((next(iter(k)), v) for k, v in support.items()), key=lambda kv: kv[1])
    labels, values = zip(*s)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.barh(labels, np.array(values) * 100, color=BLUE, height=0.7, edgecolor="white", linewidth=2)
    for y, v in enumerate(values):
        ax.text(v * 100 + 0.3, y, f"{v:.1%}", va="center", fontsize=8.5, color=INK_2)
    ax.set_xlabel("Share of orders containing the sub-category (%)")
    ax.set_title(f"Share of orders containing each sub-category\n(n = {n:,} orders)")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_lift_heatmap(transactions, tests, path):
    lift = basket.pair_lift_matrix(transactions)
    order = lift.index.tolist()
    values = np.log2(lift.loc[order, order].astype(float).values)
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, MID_GRAY, RED])
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    fig, ax = plt.subplots(figsize=(9, 7.6))
    im = ax.imshow(np.clip(values, -1, 1), cmap=cmap, norm=norm)
    ax.set_xticks(range(len(order)), order, rotation=60, ha="right")
    ax.set_yticks(range(len(order)), order)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(order)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    significant = tests[tests["q_value"] < 0.05]
    for _, row in significant.iterrows():
        for a, b in ((row.item_a, row.item_b), (row.item_b, row.item_a)):
            ax.text(order.index(b), order.index(a), "●", ha="center", va="center", fontsize=9, color=INK)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, ticks=[-1, -0.5, 0, 0.5, 1])
    cbar.ax.set_yticklabels(["≤0.5×", "0.71×", "1× (independent)", "1.41×", "≥2×"])
    cbar.outline.set_visible(False)
    ax.set_title("Lift of every sub-category pair (orders)\n"
                 "red = bought together more than chance, blue = less;  ● = significant (BH q < 0.05)",
                 fontsize=11)
    fig.text(0.01, 0.01, "Strong colours on rare items (Copiers, Machines, Supplies) rest on very few orders "
             "and are not significant.", fontsize=8.5, color=INK_2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_top_rules(rules, path, top=10):
    best = rules.sort_values("confidence", ascending=False).head(top).iloc[::-1]
    labels = [f"{a}  →  {c}" for a, c in zip(best.antecedent, best.consequent)]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.barh(labels, best.confidence * 100, color=BLUE, height=0.7, edgecolor="white", linewidth=2)
    for y, (conf, lift) in enumerate(zip(best.confidence, best.lift)):
        ax.text(conf * 100 + 0.5, y, f"{conf:.0%}   lift {lift:.2f}", va="center", fontsize=8.5, color=INK_2)
    ax.set_xlabel("Confidence: share of orders with the left side that also contain the right side (%)")
    ax.set_xlim(0, max(best.confidence) * 100 * 1.35)
    ax.set_title(f"Top {top} Apriori rules by confidence – high confidence, but lift ≈ 1")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = basket.load_data()
    transactions = basket.build_transactions(df)
    n = len(transactions)

    itemsets = basket.apriori(transactions, MIN_SUPPORT)
    rules = basket.association_rules(itemsets, n, MIN_CONFIDENCE)
    tests = basket.pair_tests(transactions)

    (REPORTS / "frequent_itemsets.csv").write_text(
        "itemset,size,support\n" + "\n".join(
            f"\"{', '.join(sorted(s))}\",{len(s)},{v:.5f}"
            for s, v in sorted(itemsets.items(), key=lambda kv: -kv[1])) + "\n", encoding="utf-8")
    rules.round(5).to_csv(REPORTS / "association_rules.csv", index=False)
    tests.round(6).to_csv(REPORTS / "pair_tests.csv", index=False)

    plot_item_support(transactions, FIGURES / "item_support.png")
    plot_lift_heatmap(transactions, tests, FIGURES / "lift_heatmap.png")
    plot_top_rules(rules, FIGURES / "top_rules.png")

    sizes = [len(t) for t in transactions]
    sig = tests[tests.q_value < 0.05]
    print(f"orders: {n}, multi-sub-category orders: {sum(s >= 2 for s in sizes)} "
          f"({sum(s >= 2 for s in sizes) / n:.1%})")
    print(f"frequent itemsets (support >= {MIN_SUPPORT:.0%}): {len(itemsets)}, "
          f"rules (confidence >= {MIN_CONFIDENCE:.0%}): {len(rules)}")
    print(f"rule lift range: {rules.lift.min():.2f} - {rules.lift.max():.2f}")
    print(f"pair lift median: {tests.lift.median():.2f}, pairs tested: {len(tests)}, "
          f"significant (q < 0.05): {len(sig)}")
    print(sig[["item_a", "item_b", "observed", "expected", "lift", "q_value"]].round(3).to_string(index=False))
    print(rules.sort_values("confidence", ascending=False).head(5).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
