import math
from itertools import combinations

import pandas as pd
import pytest

import basket

T = [frozenset(t) for t in (
    {"bread", "milk"}, {"bread", "butter", "milk"}, {"bread", "butter"},
    {"milk"}, {"bread", "milk", "eggs"}, {"butter"},
)]


def brute_force(transactions, min_support):
    items = sorted({i for t in transactions for i in t})
    out = {}
    for k in range(1, len(items) + 1):
        for combo in combinations(items, k):
            s = sum(frozenset(combo) <= t for t in transactions) / len(transactions)
            if s >= min_support:
                out[frozenset(combo)] = s
    return out


@pytest.mark.parametrize("min_support", [0.0001, 0.2, 0.34, 0.5, 0.9])
def test_apriori_matches_brute_force(min_support):
    assert basket.apriori(T, min_support) == pytest.approx(brute_force(T, min_support))


def test_apriori_max_len_and_empty():
    assert all(len(s) == 1 for s in basket.apriori(T, 0.1, max_len=1))
    assert basket.apriori([], 0.1) == {}


def test_rule_metrics_by_hand():
    itemsets = basket.apriori(T, 0.1)
    rules = basket.association_rules(itemsets, len(T))
    r = rules[(rules.antecedent == "bread") & (rules.consequent == "milk")].iloc[0]
    # bread in 4/6, milk in 4/6, both in 3/6
    assert r["count"] == 3
    assert r.support == pytest.approx(3 / 6)
    assert r.confidence == pytest.approx(3 / 4)
    assert r.lift == pytest.approx((3 / 4) / (4 / 6))
    assert r.leverage == pytest.approx(3 / 6 - (4 / 6) ** 2)


def test_min_confidence_filters_rules():
    rules = basket.association_rules(basket.apriori(T, 0.1), len(T), min_confidence=0.7)
    assert (rules.confidence >= 0.7).all()


def test_build_transactions_dedups_items_per_basket():
    df = pd.DataFrame({"Order ID": ["a", "a", "a", "b"], "Sub-Category": ["X", "X", "Y", "Y"]})
    assert sorted(map(sorted, basket.build_transactions(df))) == [["X", "Y"], ["Y"]]


def test_pair_tests_chi2_and_lift():
    tests = basket.pair_tests(T).set_index(["item_a", "item_b"])
    row = tests.loc[("bread", "milk")]
    # 2x2 table: n11=3, n10=1, n01=1, n00=1 -> chi2 = 6*(3*1-1*1)^2 / (4*2*4*2)
    assert row.chi2 == pytest.approx(6 * 4 / 64)
    assert row.p_value == pytest.approx(math.erfc(math.sqrt(row.chi2 / 2)))
    assert row.lift == pytest.approx(3 / (4 * 4 / 6))
    assert ((tests.q_value >= tests.p_value - 1e-12) & (tests.q_value <= 1)).all()


def test_benjamini_hochberg_known_values():
    p = pd.Series([0.01, 0.04, 0.03, 0.005])
    q = basket.benjamini_hochberg(p)
    assert q.tolist() == pytest.approx([0.02, 0.04, 0.04, 0.02])


def test_pair_lift_matrix_is_symmetric():
    m = basket.pair_lift_matrix(T)
    assert m.loc["bread", "milk"] == pytest.approx(m.loc["milk", "bread"])


def test_real_data_shapes():
    df = basket.load_data()
    transactions = basket.build_transactions(df)
    assert len(transactions) == df["Order ID"].nunique() == 4922
    tests = basket.pair_tests(transactions)
    assert len(tests) == 17 * 16 // 2
    assert tests.lift.median() == pytest.approx(0.96, abs=0.01)
