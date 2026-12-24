"""Step 3: can we predict which customers order again in the next 6 months?

Temporal validation: train on customers known at 2016-12-31 (label = order in Jan-Jun 2017),
test on customers known at 2017-12-31 (label = order in Jan-Jun 2018).

Usage: python src/run_classification.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import basket  # noqa: E402
import classification as clf  # noqa: E402
from run_basket import BLUE, GRID, INK, INK_2, _clean  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TRAIN_CUTOFF, TEST_CUTOFF, HORIZON = "2016-12-31", "2017-12-31", 6
DEPTHS = range(1, 8)
MIN_LEAF = 10
GRAY = "#9c9c9c"


def positive_control(train: pd.DataFrame, test: pd.DataFrame, seed: int = 0):
    """Synthetic label that truly depends on recency (+10 % label noise): the pipeline must find it."""
    rng = np.random.default_rng(seed)

    def label(data):
        y = (data["recency"] <= 120).astype(int).to_numpy()
        flip = rng.random(len(y)) < 0.10
        return np.where(flip, 1 - y, y)

    return label(train), label(test)


def plot_cv(cv: pd.DataFrame, chosen: int, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, metric, title in [(axes[0], "roc_auc", "ROC AUC"), (axes[1], "balanced_accuracy", "Balanced accuracy")]:
        mean, std = cv[f"{metric}_mean"], cv[f"{metric}_std"]
        ax.fill_between(cv.max_depth, mean - std, mean + std, color=BLUE, alpha=0.15, linewidth=0)
        ax.plot(cv.max_depth, mean, color=BLUE, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=2)
        ax.axhline(0.5, color=GRAY, linewidth=1.2, linestyle="--")
        ax.text(cv.max_depth.max(), 0.505, "chance (0.5)", ha="right", va="bottom", fontsize=8.5, color=INK_2)
        ax.set_xticks(cv.max_depth)
        ax.set_xlabel("tree depth")
        ax.set_title(f"{title} – 5-fold stratified CV (mean ± 1 sd)", fontsize=10)
        ax.set_ylim(0.3, 0.75)
        _clean(ax, "y")
    fig.suptitle(f"Choosing the tree depth: every depth stays at chance level (chosen: {chosen})",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_test_auc(results: pd.DataFrame, control_auc, path: Path,
                  title: str = "Repeat purchase is not predictable from past behaviour\n"
                               "– yet the same pipeline recovers a real signal (black, positive control)",
                  xlabel: str = "ROC AUC on the 2018 test cohort (0.5 = chance, 1 = perfect)") -> None:
    data = results[["model", "roc_auc"]].copy()
    if control_auc is not None:
        data.loc[len(data)] = ["Positive control (synthetic label)", control_auc]
    data = data.iloc[::-1]
    colors = [BLUE if not m.startswith("Positive") else INK for m in data.model]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.barh(data.model, data.roc_auc, color=colors, height=0.65, edgecolor="white", linewidth=2)
    for y, v in enumerate(data.roc_auc):
        ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=8.5, color=INK_2)
    ax.axvline(0.5, color=GRAY, linewidth=1.2, linestyle="--")
    ax.text(0.51, -0.75, "chance", fontsize=8.5, color=INK_2, va="center")
    ax.set_ylim(-1, len(data) - 0.5)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel(xlabel)
    fig.suptitle(title,
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(c: dict, train_rate: float, path: Path) -> None:
    matrix = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
    fig, ax = plt.subplots(figsize=(5.4, 4.3))
    ax.imshow(matrix, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#1b64be"]))
    for (i, j), v in np.ndenumerate(matrix):
        ax.text(j, i, f"{v}", ha="center", va="center", fontsize=12,
                color="white" if v > matrix.max() * 0.6 else INK)
    ax.set_xticks([0, 1], ["no order", "order"])
    ax.set_yticks([0, 1], ["no order", "order"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual (Jan–Jun 2018)")
    for side in ax.spines.values():
        side.set_visible(False)
    fig.suptitle(f"Decision tree – test confusion matrix\n"
                 f"No useful split: it predicts the training majority 'no order'\n"
                 f"({1 - train_rate:.0%} of customers in 2017, only {c['tn'] / sum(c.values()):.0%} in 2018)",
                 x=0.02, ha="left", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = basket.load_data()
    train = clf.make_dataset(df, TRAIN_CUTOFF, HORIZON)
    test = clf.make_dataset(df, TEST_CUTOFF, HORIZON)
    x_train = clf.feature_matrix(train)
    x_test = clf.feature_matrix(test, list(x_train.columns))
    y_train, y_test = train.target.to_numpy(), test.target.to_numpy()

    cv = pd.DataFrame([clf.cross_validate(x_train, y_train, d, MIN_LEAF) for d in DEPTHS])
    chosen = int(cv.loc[cv.roc_auc_mean.idxmax(), "max_depth"])

    rows = []
    majority = int(y_train.mean() >= 0.5)
    rows.append({"model": "Baseline: majority class",
                 **clf.metrics(y_test, np.full(len(y_test), majority), np.full(len(y_test), 0.5))})
    rule = (test.recency <= 120).astype(int).to_numpy()
    rows.append({"model": "Baseline: ordered in last 120 days", **clf.metrics(y_test, rule, -test.recency.to_numpy())})
    tree = clf.DecisionTree(chosen, MIN_LEAF).fit(x_train, y_train)
    proba = tree.predict_proba(x_test)
    tree_pred = (proba >= 0.5).astype(int)
    rows.append({"model": f"Decision tree (from scratch, depth {chosen})", **clf.metrics(y_test, tree_pred, proba)})
    benchmarks = {
        "Logistic regression (sklearn)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random forest (sklearn)": RandomForestClassifier(300, min_samples_leaf=5, random_state=0),
        "Gradient boosting (sklearn)": GradientBoostingClassifier(random_state=0),
    }
    for name, model in benchmarks.items():
        p = model.fit(x_train, y_train).predict_proba(x_test)[:, 1]
        rows.append({"model": name, **clf.metrics(y_test, (p >= 0.5).astype(int), p)})
    results = pd.DataFrame(rows)

    yc_train, yc_test = positive_control(train, test)
    control_tree = clf.DecisionTree(2, MIN_LEAF).fit(x_train, yc_train)
    pc = control_tree.predict_proba(x_test)
    control = clf.metrics(yc_test, (pc >= 0.5).astype(int), pc)

    cv.round(4).to_csv(REPORTS / "classification_cv.csv", index=False)
    results.round(4).to_csv(REPORTS / "classification_test.csv", index=False)
    (REPORTS / "decision_tree_rules.txt").write_text(
        "\n".join(tree.rules() + ["", "Positive control tree (synthetic recency label):"] + control_tree.rules())
        + "\n", encoding="utf-8")

    plot_cv(cv, chosen, FIGURES / "classification_cv.png")
    plot_test_auc(results, control["roc_auc"], FIGURES / "classification_test_auc.png")
    plot_confusion(clf.confusion(y_test, tree_pred), y_train.mean(), FIGURES / "classification_confusion.png")

    print(f"train: {len(train)} customers, positive rate {y_train.mean():.1%} | "
          f"test: {len(test)} customers, positive rate {y_test.mean():.1%}")
    print(cv[["max_depth", "roc_auc_mean", "roc_auc_std", "balanced_accuracy_mean"]].round(3).to_string(index=False))
    print(f"chosen depth: {chosen}")
    print(results.round(3).to_string(index=False))
    print(f"positive control: AUC {control['roc_auc']:.3f}, balanced accuracy {control['balanced_accuracy']:.3f}")
    print("\n".join(tree.rules()))


if __name__ == "__main__":
    main()
