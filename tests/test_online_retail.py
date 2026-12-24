"""Step 4 building blocks. The full Online Retail II run needs a 45 MB download, so it is not run in CI."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

import basket
import datasets as ds
import segmentation as seg


def test_clean_online_retail_rules():
    raw = pd.DataFrame({
        "Invoice": ["1", "1", "1", "C2", "3", "3", "4", "5"],
        "StockCode": ["X1", "X1", "Y1", "X1", "POST", "x1", "Z1", "GIFT_0001_10"],
        "Description": ["Cup", "Cup", "Plate", "Cup", "Postage", "cup", "Bowl", "Voucher"],
        "Quantity": [2, 2, 1, -2, 1, 3, 0, 1],
        "InvoiceDate": pd.to_datetime(["2010-01-01"] * 8),
        "Price": [1.5, 1.5, 4.0, 1.5, 15.0, 1.5, 2.0, 10.0],
        "Customer ID": [12345.0, 12345.0, 12345.0, 12345.0, np.nan, np.nan, 1.0, 1.0],
        "Country": ["United Kingdom"] * 8,
    })
    clean, log = ds.clean_online_retail(raw)
    assert log["duplicate rows (the two Excel sheets overlap in Dec 2010)"] == 1
    assert log["cancellations (invoice starting with C)"] == 1
    assert log["quantity <= 0 or price <= 0"] == 1
    assert log["non-product stock codes (postage, fees, adjustments)"] == 2
    assert clean["Item"].tolist() == ["X1", "Y1", "X1"]            # stock codes upper-cased
    assert clean["Sales"].tolist() == [3.0, 4.0, 4.5]
    assert clean["Customer ID"].tolist()[:2] == ["12345", "12345"]
    assert pd.isna(clean["Customer ID"].iloc[2])


def test_apriori_count_paths_agree_on_large_baskets():
    rng = np.random.default_rng(0)
    items = [f"i{j}" for j in range(30)]
    transactions = [frozenset(rng.choice(items, size=rng.integers(1, 25), replace=False))
                    for _ in range(300)]
    found = basket.apriori(transactions, 0.15)
    for itemset, support in found.items():
        assert support == pytest.approx(sum(itemset <= t for t in transactions) / 300)
    # completeness for pairs: every frequent pair is found
    for a, b in combinations(items, 2):
        s = sum({a, b} <= t for t in transactions) / 300
        assert (frozenset((a, b)) in found) == (s >= 0.15)


def test_pair_tests_restricted_to_items():
    t = [frozenset(x) for x in ({"a", "b", "c"}, {"a", "b"}, {"c"}, {"a", "c"})]
    tests = basket.pair_tests(t, ["a", "b"])
    assert len(tests) == 1 and tests.loc[0, ["item_a", "item_b", "observed"]].tolist() == ["a", "b", 2]


def test_chunked_silhouette_matches_direct_formula():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(120, 3))
    labels = rng.integers(0, 3, 120)
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    scores = []
    for i in range(len(x)):
        same = labels == labels[i]
        a = d[i, same].sum() / (same.sum() - 1)
        b = min(d[i, labels == c].mean() for c in set(labels) if c != labels[i])
        scores.append((b - a) / max(a, b))
    assert seg.silhouette(x, labels, chunk=7) == pytest.approx(np.mean(scores))


def test_item_names_takes_most_frequent_description():
    df = pd.DataFrame({"Item": ["A", "A", "A", "B"], "Product Name": ["CUP", "CUP", "CUP ", "PLATE"]})
    assert ds.item_names(df).to_dict() == {"A": "CUP", "B": "PLATE"}
