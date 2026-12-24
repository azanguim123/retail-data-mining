"""Step 4: the same pipeline on real transactions (UCI Online Retail II, CC BY 4.0).

Downloads the data on first run (~45 MB, cached in data/raw/, not committed).
Usage: python src/run_online_retail.py
"""
from __future__ import annotations

import json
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
import datasets as ds  # noqa: E402
import segmentation as seg  # noqa: E402
from run_basket import BLUE, INK_2, _clean  # noqa: E402
from run_classification import plot_test_auc  # noqa: E402
from run_segmentation import plot_choose_k, plot_profiles  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "online_retail"
FIG = OUT / "figures"

MIN_SUPPORT, MIN_CONFIDENCE = 0.02, 0.30
K = 4
TRAIN_CUTOFF, TEST_CUTOFF, HORIZON = "2010-08-31", "2011-08-31", 3   # label: order in Sep-Nov
MIN_LEAF = 10
ORDER = ["Champions", "Recent active", "Fading", "Lost / low value"]


def short(name: str, width: int = 34) -> str:
    name = name.title()
    return name if len(name) <= width else name[:width - 1] + "…"


def plot_top_rules(rules: pd.DataFrame, path: Path, top: int = 12) -> None:
    best = rules.iloc[::-1].tail(top)
    labels = [f"{a}  →  {c}" for a, c in zip(best.antecedent_name, best.consequent_name)]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.barh(labels, best.lift, color=BLUE, height=0.7, edgecolor="white", linewidth=2)
    for y, (lift, conf, cnt) in enumerate(zip(best.lift, best.confidence, best["count"])):
        ax.text(lift + 0.3, y, f"lift {lift:.1f}   conf. {conf:.0%}   {cnt} orders", va="center",
                fontsize=8.5, color=INK_2)
    ax.set_xlim(0, best.lift.max() * 1.6)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_xlabel("Lift: how many times more often bought together than if independent")
    fig.suptitle(f"Online Retail II – strongest association rules (support ≥ {MIN_SUPPORT:.0%}, "
                 f"one rule per item pair)", x=0.01, ha="left", fontsize=11, fontweight="bold")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def basket_step(df: pd.DataFrame, names: pd.Series) -> dict:
    transactions = basket.build_transactions(df, item_col="Item")
    n = len(transactions)
    itemsets = basket.apriori(transactions, MIN_SUPPORT)
    rules = basket.association_rules(itemsets, n, MIN_CONFIDENCE)

    def label(codes: str) -> str:
        return " + ".join(short(names.get(c, c), 30) for c in codes.split(", "))

    rules["antecedent_name"] = rules.antecedent.map(label)
    rules["consequent_name"] = rules.consequent.map(label)
    frequent_items = [next(iter(s)) for s in itemsets if len(s) == 1]
    tests = basket.pair_tests(transactions, frequent_items)
    rules.round(5).to_csv(OUT / "association_rules.csv", index=False)
    tests.round(6).to_csv(OUT / "pair_tests_frequent_items.csv", index=False)
    # product names of the frequent items, for the Streamlit app
    (names.reindex(sorted(frequent_items)).str.title().rename("name").rename_axis("item")
     .to_csv(OUT / "item_names.csv"))

    # one rule per itemset (the direction with the higher confidence) for the chart
    rules["itemset"] = [frozenset(a.split(", ") + c.split(", ")) for a, c in zip(rules.antecedent, rules.consequent)]
    distinct = (rules.sort_values("confidence", ascending=False).drop_duplicates("itemset")
                .sort_values("lift", ascending=False))
    plot_top_rules(distinct, FIG / "top_rules.png")

    sizes = np.array([len(t) for t in transactions])
    sig = tests[tests.q_value < 0.05]
    return {
        "orders": n, "items": int(df.Item.nunique()), "median_items_per_order": float(np.median(sizes)),
        "frequent_itemsets": len(itemsets), "frequent_items": len(frequent_items),
        "max_itemset_size": max(map(len, itemsets)), "rules": len(rules),
        "rule_lift_min": float(rules.lift.min()), "rule_lift_max": float(rules.lift.max()),
        "pairs_tested": len(tests), "pairs_significant": len(sig),
        "pairs_significant_positive": int((sig.lift > 1).sum()), "pair_lift_median": float(tests.lift.median()),
        "pairs_lift_above_10": int((tests.lift > 10).sum()),
        "top_rules": distinct.head(8)[["antecedent_name", "consequent_name", "count", "confidence", "lift"]]
        .round(3).to_dict("records"),
    }


def segmentation_step(customers: pd.DataFrame) -> dict:
    rfm = seg.rfm_table(customers)
    x = seg.prepare_features(rfm)
    scores = seg.choose_k(x)
    result = seg.kmeans(x, K)
    prof = seg.profile(rfm, result.labels)
    mapping = seg.name_segments(prof)
    prof = prof.rename(index=mapping).loc[ORDER]
    names = pd.Series(result.labels, index=rfm.index).map(mapping)
    stability = [seg.adjusted_rand_index(result.labels, seg.kmeans(x, K, seed=s).labels) for s in range(1, 6)]
    scores.round(4).to_csv(OUT / "choose_k.csv", index=False)
    prof.round(4).to_csv(OUT / "segment_profiles.csv")
    rfm.join(seg.rfm_scores(rfm)).assign(segment=names).to_csv(OUT / "customer_segments.csv")
    plot_choose_k(scores, FIG / "choose_k.png", K,
                  "Online Retail II – choosing k: silhouette peaks locally at k = 4")
    plot_profiles(prof, FIG / "segment_profiles.png", "Online Retail II – segment profiles (RFM + k-means, k = 4)", "£")
    return {"customers": len(rfm), "silhouette_by_k": scores.set_index("k").silhouette.round(3).to_dict(),
            "stability_ari_min": float(min(stability)), "profiles": prof.round(3).reset_index().to_dict("records")}


def classification_step(df: pd.DataFrame) -> dict:
    train = clf.make_dataset(df, TRAIN_CUTOFF, HORIZON, item_col="Item")
    test = clf.make_dataset(df, TEST_CUTOFF, HORIZON, item_col="Item")
    x_train = clf.feature_matrix(train)
    x_test = clf.feature_matrix(test, list(x_train.columns))
    y_train, y_test = train.target.to_numpy(), test.target.to_numpy()
    cv = pd.DataFrame([clf.cross_validate(x_train, y_train, d, MIN_LEAF) for d in range(1, 8)])
    depth = int(cv.loc[cv.roc_auc_mean.idxmax(), "max_depth"])

    rows = [{"model": "Baseline: majority class",
             **clf.metrics(y_test, np.full(len(y_test), int(y_train.mean() >= 0.5)), np.full(len(y_test), 0.5))}]
    rows.append({"model": "Baseline: ordered in last 90 days",
                 **clf.metrics(y_test, (test.recency <= 90).astype(int).to_numpy(), -test.recency.to_numpy())})
    tree = clf.DecisionTree(depth, MIN_LEAF).fit(x_train, y_train)
    proba = tree.predict_proba(x_test)
    rows.append({"model": f"Decision tree (from scratch, depth {depth})",
                 **clf.metrics(y_test, (proba >= 0.5).astype(int), proba)})
    for name, model in {
        "Logistic regression (sklearn)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Random forest (sklearn)": RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=-1),
        "Gradient boosting (sklearn)": GradientBoostingClassifier(random_state=0),
    }.items():
        p = model.fit(x_train, y_train).predict_proba(x_test)[:, 1]
        rows.append({"model": name, **clf.metrics(y_test, (p >= 0.5).astype(int), p)})
    results = pd.DataFrame(rows)
    cv.round(4).to_csv(OUT / "classification_cv.csv", index=False)
    results.round(4).to_csv(OUT / "classification_test.csv", index=False)
    (OUT / "decision_tree_rules.txt").write_text("\n".join(tree.rules()) + "\n", encoding="utf-8")
    importance = tree.feature_importance()
    plot_test_auc(results, None, FIG / "classification_test_auc.png",
                  "Online Retail II – repeat purchase (Sep–Nov 2011) IS predictable:\n"
                  "every model clearly beats chance, recency carries most of the signal",
                  "ROC AUC on the 2011 test cohort (0.5 = chance, 1 = perfect)")
    return {"train_customers": len(train), "train_positive_rate": float(y_train.mean()),
            "test_customers": len(test), "test_positive_rate": float(y_test.mean()),
            "cv_auc_by_depth": cv.set_index("max_depth").roc_auc_mean.round(3).to_dict(), "depth": depth,
            "results": results.round(3).to_dict("records"),
            "tree_importance": importance[importance > 0].round(3).to_dict()}


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    raw = ds._raw_online_retail()
    df, cleaning = ds.clean_online_retail(raw)
    names = ds.item_names(df)
    customers = df.dropna(subset=["Customer ID"])
    summary = {"period": [str(df["Order Date"].min().date()), str(df["Order Date"].max().date())],
               "cleaning": cleaning,
               "basket": basket_step(df, names),
               "segmentation": segmentation_step(customers),
               "classification": classification_step(df)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
