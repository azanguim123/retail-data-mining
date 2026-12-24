"""Repeat-purchase prediction: point-in-time features, CART decision tree (from scratch), metrics.

Features are computed only from orders up to a cutoff date; the label says whether the customer
orders in the following window. Training and test sets use different cutoffs (temporal validation),
so the model is always evaluated on a future it has not seen.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

NUMERIC = ["recency", "frequency", "monetary", "avg_order_value", "tenure",
           "orders_last_180d", "sales_last_180d", "n_sub_categories"]


# ------------------------------------------------------------------ dataset
def make_dataset(df: pd.DataFrame, cutoff: str, horizon_months: int = 6,
                 item_col: str = "Sub-Category") -> pd.DataFrame:
    """One row per customer seen up to `cutoff`; label = at least one order in the next window."""
    cut = pd.Timestamp(cutoff)
    end = cut + pd.DateOffset(months=horizon_months)
    df = df.dropna(subset=["Customer ID"])
    past = df[df["Order Date"] <= cut]
    future = df[(df["Order Date"] > cut) & (df["Order Date"] <= end)]
    g = past.groupby("Customer ID")
    recent = past[past["Order Date"] > cut - pd.Timedelta(days=180)].groupby("Customer ID")
    orders = g["Order ID"].nunique()
    sales = g["Sales"].sum()
    data = pd.DataFrame({
        "recency": (cut - g["Order Date"].max()).dt.days,
        "frequency": orders,
        "monetary": sales,
        "avg_order_value": sales / orders,
        "tenure": (cut - g["Order Date"].min()).dt.days,
        "orders_last_180d": recent["Order ID"].nunique(),
        "sales_last_180d": recent["Sales"].sum(),
        "n_sub_categories": g[item_col].nunique(),
        "region": g["Region"].agg(lambda s: s.mode().iloc[0]),
    })
    if "Segment" in past:
        data["segment"] = g["Segment"].first()
    data[["orders_last_180d", "sales_last_180d"]] = data[["orders_last_180d", "sales_last_180d"]].fillna(0)
    data["target"] = data.index.isin(future["Customer ID"].unique()).astype(int)
    return data


def feature_matrix(data: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Numeric features + one-hot segment/region, aligned on `columns` when given (test set)."""
    categorical = [c for c in ("segment", "region") if c in data]
    x = pd.concat([data[NUMERIC].astype(float), pd.get_dummies(data[categorical], dtype=float)], axis=1)
    if columns is not None:
        x = x.reindex(columns=columns, fill_value=0.0)
    return x


# ------------------------------------------------------------------ CART
@dataclass
class Node:
    prediction: float                  # share of positives in the node
    samples: int
    gini: float
    feature: Optional[int] = None
    threshold: Optional[float] = None
    left: Optional["Node"] = None      # feature <= threshold
    right: Optional["Node"] = None
    gain: float = 0.0


def gini(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    p = y.mean()
    return 2 * p * (1 - p)


def _best_split(x: np.ndarray, y: np.ndarray, min_samples_leaf: int):
    n = len(y)
    parent = gini(y)
    best = (None, None, 0.0)
    for j in range(x.shape[1]):
        order = np.argsort(x[:, j], kind="stable")
        xs, ys = x[order, j], y[order]
        pos_left = np.cumsum(ys)[:-1]
        n_left = np.arange(1, n)
        valid = (xs[1:] != xs[:-1]) & (n_left >= min_samples_leaf) & (n - n_left >= min_samples_leaf)
        if not valid.any():
            continue
        p_l = pos_left / n_left
        p_r = (ys.sum() - pos_left) / (n - n_left)
        weighted = (n_left * 2 * p_l * (1 - p_l) + (n - n_left) * 2 * p_r * (1 - p_r)) / n
        gain = np.where(valid, parent - weighted, -np.inf)
        i = int(np.argmax(gain))
        if gain[i] > best[2] + 1e-12:
            best = (j, (xs[i] + xs[i + 1]) / 2, float(gain[i]))
    return best


@dataclass
class DecisionTree:
    max_depth: int = 3
    min_samples_leaf: int = 10
    root: Optional[Node] = None
    feature_names: List[str] = field(default_factory=list)

    def fit(self, x, y) -> "DecisionTree":
        if isinstance(x, pd.DataFrame):
            self.feature_names = list(x.columns)
            x = x.to_numpy(dtype=float)
        self.root = self._grow(np.asarray(x, dtype=float), np.asarray(y, dtype=float), 0)
        return self

    def _grow(self, x, y, depth) -> Node:
        node = Node(prediction=float(y.mean()), samples=len(y), gini=gini(y))
        if depth >= self.max_depth or node.gini == 0.0 or len(y) < 2 * self.min_samples_leaf:
            return node
        j, threshold, gain = _best_split(x, y, self.min_samples_leaf)
        if j is None:
            return node
        mask = x[:, j] <= threshold
        node.feature, node.threshold, node.gain = j, threshold, gain
        node.left = self._grow(x[mask], y[mask], depth + 1)
        node.right = self._grow(x[~mask], y[~mask], depth + 1)
        return node

    def predict_proba(self, x) -> np.ndarray:
        x = x.to_numpy(dtype=float) if isinstance(x, pd.DataFrame) else np.asarray(x, dtype=float)
        out = np.empty(len(x))
        for i, row in enumerate(x):
            node = self.root
            while node.feature is not None:
                node = node.left if row[node.feature] <= node.threshold else node.right
            out[i] = node.prediction
        return out

    def predict(self, x, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(x) >= threshold).astype(int)

    def feature_importance(self) -> pd.Series:
        """Total weighted Gini decrease per feature, normalised to 1."""
        imp = np.zeros(len(self.feature_names))

        def walk(node: Node):
            if node.feature is None:
                return
            imp[node.feature] += node.gain * node.samples
            walk(node.left)
            walk(node.right)

        walk(self.root)
        total = imp.sum()
        return pd.Series(imp / total if total else imp, index=self.feature_names).sort_values(ascending=False)

    def rules(self) -> List[str]:
        """Text rules, one per leaf."""
        out = []

        def walk(node: Node, conditions):
            if node.feature is None:
                cond = " AND ".join(conditions) or "(all customers)"
                out.append(f"IF {cond} THEN P(repeat) = {node.prediction:.0%}  (n = {node.samples})")
                return
            name = self.feature_names[node.feature]
            walk(node.left, conditions + [f"{name} <= {node.threshold:,.1f}"])
            walk(node.right, conditions + [f"{name} > {node.threshold:,.1f}"])

        walk(self.root, [])
        return out


# ------------------------------------------------------------------ evaluation
def confusion(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {"tp": int(((y_true == 1) & (y_pred == 1)).sum()), "fp": int(((y_true == 0) & (y_pred == 1)).sum()),
            "fn": int(((y_true == 1) & (y_pred == 0)).sum()), "tn": int(((y_true == 0) & (y_pred == 0)).sum())}


def roc_auc(y_true, scores) -> float:
    """Probability that a random positive scores higher than a random negative (ties count 1/2)."""
    y_true, scores = np.asarray(y_true), np.asarray(scores, dtype=float)
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    n_pos, n_neg = (y_true == 1).sum(), (y_true == 0).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def metrics(y_true, y_pred, scores=None) -> dict:
    c = confusion(y_true, y_pred)
    precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    specificity = c["tn"] / (c["tn"] + c["fp"]) if c["tn"] + c["fp"] else 0.0
    out = {
        "accuracy": (c["tp"] + c["tn"]) / sum(c.values()),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }
    out["roc_auc"] = roc_auc(y_true, scores) if scores is not None else float("nan")
    return out


def stratified_folds(y, k: int = 5, seed: int = 0) -> List[np.ndarray]:
    """Fold index arrays with the same class balance in each fold."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    folds = [[] for _ in range(k)]
    for cls in np.unique(y):
        idx = rng.permutation(np.where(y == cls)[0])
        for i, part in enumerate(np.array_split(idx, k)):
            folds[i].extend(part.tolist())
    return [np.array(sorted(f)) for f in folds]


def cross_validate(x: pd.DataFrame, y: np.ndarray, max_depth: int, min_samples_leaf: int = 10,
                   k: int = 5, seed: int = 0) -> dict:
    scores = []
    folds = stratified_folds(y, k, seed)
    for test_idx in folds:
        train_idx = np.setdiff1d(np.arange(len(y)), test_idx)
        tree = DecisionTree(max_depth, min_samples_leaf).fit(x.iloc[train_idx], y[train_idx])
        proba = tree.predict_proba(x.iloc[test_idx])
        scores.append(metrics(y[test_idx], (proba >= 0.5).astype(int), proba))
    frame = pd.DataFrame(scores)
    return {"max_depth": max_depth, **{f"{m}_mean": frame[m].mean() for m in frame},
            **{f"{m}_std": frame[m].std() for m in ("balanced_accuracy", "roc_auc")}}
