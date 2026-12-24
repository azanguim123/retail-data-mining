import numpy as np
import pandas as pd
import pytest

import basket
import segmentation as seg


def blobs(seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0], [8, 0], [0, 8]])
    x = np.vstack([c + rng.normal(scale=0.5, size=(40, 2)) for c in centers])
    return x, np.repeat([0, 1, 2], 40)


def test_kmeans_recovers_separated_blobs():
    x, truth = blobs()
    res = seg.kmeans(x, 3, seed=1)
    assert seg.adjusted_rand_index(res.labels, truth) == pytest.approx(1.0)
    assert np.bincount(res.labels).tolist() == [40, 40, 40]
    assert res.inertia == pytest.approx(((x - res.centers[res.labels]) ** 2).sum())


def test_kmeans_labels_sorted_by_size():
    x = np.vstack([np.zeros((30, 2)), np.full((10, 2), 9.0)])
    res = seg.kmeans(x, 2)
    assert np.bincount(res.labels).tolist() == [30, 10]


def test_silhouette_by_hand():
    # two points per cluster, clusters 10 apart on a line
    x = np.array([[0.0], [1.0], [10.0], [11.0]])
    labels = np.array([0, 0, 1, 1])
    # point 0: a = 1, b = mean(10, 11) = 10.5 -> s = 9.5 / 10.5 ; by symmetry all equal pairs
    s0 = (10.5 - 1) / 10.5
    s1 = (9.5 - 1) / 9.5
    assert seg.silhouette(x, labels) == pytest.approx((s0 + s1 + s1 + s0) / 4)
    assert seg.silhouette(x, np.zeros(4, dtype=int)) == 0.0


def test_adjusted_rand_index_known_values():
    a = np.array([0, 0, 1, 1])
    assert seg.adjusted_rand_index(a, np.array([5, 5, 7, 7])) == pytest.approx(1.0)
    # sklearn.metrics.adjusted_rand_score([0,0,1,1],[0,1,0,1]) == -0.5
    assert seg.adjusted_rand_index(a, np.array([0, 1, 0, 1])) == pytest.approx(-0.5)


def test_rfm_table_small_example():
    df = pd.DataFrame({
        "Customer ID": ["a", "a", "a", "b"],
        "Order ID": ["o1", "o1", "o2", "o3"],
        "Order Date": pd.to_datetime(["2018-01-01", "2018-01-01", "2018-01-10", "2018-01-05"]),
        "Sales": [10.0, 5.0, 20.0, 7.0],
    })
    rfm = seg.rfm_table(df)
    assert rfm.loc["a"].tolist() == [1, 2, 35.0]   # snapshot = last date + 1 day
    assert rfm.loc["b"].tolist() == [6, 1, 7.0]


def test_rfm_scores_direction():
    rfm = pd.DataFrame({"recency": [1, 10, 100, 200, 300], "frequency": [9, 7, 5, 3, 1],
                        "monetary": [500, 400, 300, 200, 100]}, index=list("abcde"))
    sc = seg.rfm_scores(rfm)
    assert sc.loc["a", ["R", "F", "M"]].tolist() == [5, 5, 5]
    assert sc.loc["e", "RFM"] == 111


def test_prepare_features_standardised():
    rfm = pd.DataFrame({"recency": [1, 10, 100], "frequency": [1, 2, 3], "monetary": [10, 100, 1000]})
    x = seg.prepare_features(rfm)
    assert np.allclose(x.mean(axis=0), 0) and np.allclose(x.std(axis=0), 1)


def test_name_segments():
    prof = pd.DataFrame({"monetary_median": [100, 4000, 2000, 300],
                         "recency_median": [150, 70, 20, 300]}, index=[0, 1, 2, 3])
    assert seg.name_segments(prof) == {1: "Champions", 3: "Lost / low value",
                                       2: "Recent active", 0: "Fading"}


def test_real_data_segmentation_is_stable():
    rfm = seg.rfm_table(basket.load_data())
    assert len(rfm) == 793
    x = seg.prepare_features(rfm)
    a, b = seg.kmeans(x, 4, seed=0), seg.kmeans(x, 4, seed=3)
    assert seg.adjusted_rand_index(a.labels, b.labels) > 0.9
