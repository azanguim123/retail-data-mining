"""Market basket analysis: transactions, Apriori frequent itemsets and association rules.

Apriori is implemented from scratch (level-wise candidate generation + pruning by the
"every subset of a frequent itemset is frequent" property) so each step stays readable.
"""
from __future__ import annotations

import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "superstore.csv"

Itemset = FrozenSet[str]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["Order Date", "Ship Date"], dayfirst=True)


def build_transactions(df: pd.DataFrame, basket_col: str = "Order ID",
                       item_col: str = "Sub-Category") -> List[Itemset]:
    """One transaction per basket (order or customer), holding the distinct items in it."""
    return [frozenset(items) for items in df.groupby(basket_col)[item_col].agg(set)]


def _count(transactions: List[Itemset], candidates: Iterable[Itemset], k: int) -> Counter:
    """Support counts of k-candidates.

    Each transaction is first reduced to the items that occur in some candidate; then, per
    transaction, the cheaper way is used: enumerate its k-subsets, or test every candidate.
    """
    counts: Counter = Counter()
    candidates = set(candidates)
    if not candidates:
        return counts
    useful = frozenset().union(*candidates)
    for t in transactions:
        t = t & useful
        if len(t) < k:
            continue
        if math.comb(len(t), k) <= len(candidates):
            for subset in combinations(sorted(t), k):
                s = frozenset(subset)
                if s in candidates:
                    counts[s] += 1
        else:
            for c in candidates:
                if c <= t:
                    counts[c] += 1
    return counts


def _generate_candidates(frequent: List[Itemset], k: int) -> set:
    """Join frequent (k-1)-itemsets into k-itemsets and prune those with an infrequent subset."""
    previous = set(frequent)
    candidates = set()
    for a, b in combinations(frequent, 2):
        union = a | b
        if len(union) == k and all(frozenset(s) in previous for s in combinations(union, k - 1)):
            candidates.add(union)
    return candidates


def apriori(transactions: List[Itemset], min_support: float,
            max_len: int | None = None) -> Dict[Itemset, float]:
    """Return every itemset whose support (share of transactions containing it) >= min_support."""
    n = len(transactions)
    if n == 0:
        return {}
    min_count = min_support * n
    item_counts = Counter(item for t in transactions for item in t)
    level = {frozenset([i]): c for i, c in item_counts.items() if c >= min_count}
    result = {s: c / n for s, c in level.items()}
    k = 2
    while level and (max_len is None or k <= max_len):
        candidates = _generate_candidates(list(level), k)
        counts = _count(transactions, candidates, k)
        level = {s: c for s, c in counts.items() if c >= min_count}
        result.update({s: c / n for s, c in level.items()})
        k += 1
    return result


def association_rules(itemsets: Dict[Itemset, float], n_transactions: int,
                      min_confidence: float = 0.0) -> pd.DataFrame:
    """Rules A -> C from frequent itemsets, with support, confidence, lift, leverage and count."""
    rows = []
    for itemset, support in itemsets.items():
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for antecedent in map(frozenset, combinations(itemset, r)):
                consequent = itemset - antecedent
                sup_a, sup_c = itemsets[antecedent], itemsets[consequent]
                confidence = support / sup_a
                if confidence < min_confidence:
                    continue
                rows.append({
                    "antecedent": ", ".join(sorted(antecedent)),
                    "consequent": ", ".join(sorted(consequent)),
                    "count": round(support * n_transactions),
                    "support": support,
                    "confidence": confidence,
                    "lift": confidence / sup_c,
                    "leverage": support - sup_a * sup_c,
                })
    columns = ["antecedent", "consequent", "count", "support", "confidence", "lift", "leverage"]
    rules = pd.DataFrame(rows, columns=columns)
    return rules.sort_values(["lift", "support"], ascending=False, ignore_index=True)


def benjamini_hochberg(p_values: pd.Series) -> pd.Series:
    """False-discovery-rate adjusted p-values (q-values), in the original order."""
    order = p_values.sort_values().index
    m = len(p_values)
    ranked = p_values.loc[order] * m / pd.Series(range(1, m + 1), index=order)
    q = ranked[::-1].cummin()[::-1].clip(upper=1.0)
    return q.loc[p_values.index]


def _pair_counts(transactions: List[Itemset], items: Iterable[str] | None):
    """Single and pair counts, restricted to `items` (all items when None)."""
    keep = frozenset(items) if items is not None else frozenset(i for t in transactions for i in t)
    single: Counter = Counter()
    pairs: Counter = Counter()
    for t in transactions:
        t = sorted(t & keep)
        single.update(t)
        pairs.update(frozenset(p) for p in combinations(t, 2))
    return sorted(keep), single, pairs


def pair_tests(transactions: List[Itemset], items: Iterable[str] | None = None) -> pd.DataFrame:
    """Chi-square test of independence (2x2 presence table) for every item pair.

    Lift alone is not evidence: with thousands of baskets, many pairs drift away from 1 by
    chance. q_value applies the Benjamini-Hochberg correction for testing all pairs at once.
    """
    n = len(transactions)
    items, single, pairs = _pair_counts(transactions, items)
    rows = []
    for a, b in combinations(items, 2):
        n11 = pairs[frozenset((a, b))]
        n10, n01 = single[a] - n11, single[b] - n11
        n00 = n - n11 - n10 - n01
        expected = single[a] * single[b] / n
        denominator = (n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)
        chi2 = n * (n11 * n00 - n10 * n01) ** 2 / denominator if denominator else 0.0
        rows.append({"item_a": a, "item_b": b, "observed": n11, "expected": expected,
                     "lift": n11 / expected if expected else float("nan"),
                     "chi2": chi2, "p_value": math.erfc(math.sqrt(chi2 / 2))})
    tests = pd.DataFrame(rows)
    tests["q_value"] = benjamini_hochberg(tests["p_value"])
    return tests.sort_values("p_value", ignore_index=True)


def pair_lift_matrix(transactions: List[Itemset], items: Iterable[str] | None = None) -> pd.DataFrame:
    """Lift of every item pair (observed co-occurrence / co-occurrence expected if independent)."""
    n = len(transactions)
    items, single, pairs = _pair_counts(transactions, items)
    matrix = pd.DataFrame(index=items, columns=items, dtype=float)
    for a in items:
        for b in items:
            if a == b:
                continue
            observed = pairs[frozenset((a, b))] / n
            matrix.loc[a, b] = observed / ((single[a] / n) * (single[b] / n))
    return matrix
