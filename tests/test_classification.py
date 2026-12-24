import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

import basket
import classification as clf
from run_classification import positive_control


@pytest.fixture(scope="module")
def data():
    df = basket.load_data()
    train = clf.make_dataset(df, "2016-12-31")
    test = clf.make_dataset(df, "2017-12-31")
    x_train = clf.feature_matrix(train)
    return df, train, test, x_train, clf.feature_matrix(test, list(x_train.columns))


def test_gini():
    assert clf.gini(np.array([1, 1, 0, 0])) == pytest.approx(0.5)
    assert clf.gini(np.array([1, 1, 1])) == 0.0


def test_tree_learns_a_threshold():
    x = np.arange(20, dtype=float).reshape(-1, 1)
    y = (x[:, 0] >= 12).astype(int)
    tree = clf.DecisionTree(max_depth=2, min_samples_leaf=1).fit(x, y)
    assert tree.root.threshold == pytest.approx(11.5)
    assert (tree.predict(x) == y).all()


@pytest.mark.parametrize("depth,leaf", [(1, 10), (2, 10), (3, 10)])
def test_tree_matches_sklearn_on_real_data(data, depth, leaf):
    _, train, _, x_train, x_test = data
    mine = clf.DecisionTree(depth, leaf).fit(x_train, train.target).predict_proba(x_test)
    ref = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=0)
    ref = ref.fit(x_train, train.target).predict_proba(x_test)[:, 1]
    assert np.allclose(mine, ref)


def _leaves(node):
    return [node] if node.feature is None else _leaves(node.left) + _leaves(node.right)


def test_deep_tree_reaches_same_training_impurity_as_sklearn(data):
    # deeper trees meet equal-gain splits; sklearn breaks those ties in a random feature order,
    # so compare the total weighted leaf impurity, which must be identical
    _, train, _, x_train, _ = data
    mine = clf.DecisionTree(5, 5).fit(x_train, train.target)
    ref = DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=0).fit(x_train, train.target).tree_
    leaf = ref.children_left == -1
    assert sum(n.samples * n.gini for n in _leaves(mine.root)) == pytest.approx(
        float((ref.n_node_samples[leaf] * ref.impurity[leaf]).sum()))


def test_roc_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.random(200) + y * 0.3, 1)    # ties on purpose
    assert clf.roc_auc(y, s) == pytest.approx(roc_auc_score(y, s))


def test_metrics_by_hand():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([1, 1, 0, 1, 0, 0, 0, 0])
    m = clf.metrics(y, p)
    assert clf.confusion(y, p) == {"tp": 2, "fp": 1, "fn": 1, "tn": 4}
    assert m["accuracy"] == pytest.approx(6 / 8)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 4 / 5) / 2)


def test_stratified_folds_partition_and_balance():
    y = np.array([1] * 30 + [0] * 70)
    folds = clf.stratified_folds(y, 5)
    assert sorted(np.concatenate(folds).tolist()) == list(range(100))
    assert all(y[f].sum() == 6 for f in folds)


def test_dataset_has_no_leakage(data):
    df, train, _, _, _ = data
    past = df[df["Order Date"] <= "2016-12-31"]
    assert set(train.index) == set(past["Customer ID"])
    assert (train.recency >= 0).all()
    assert train.frequency.sum() == past["Order ID"].nunique()
    assert train.target.mean() == pytest.approx(0.432, abs=0.001)


def test_positive_control_is_recovered(data):
    _, train, test, x_train, x_test = data
    y_train, y_test = positive_control(train, test)
    proba = clf.DecisionTree(2, 10).fit(x_train, y_train).predict_proba(x_test)
    assert clf.roc_auc(y_test, proba) > 0.8


def test_feature_importance_sums_to_one(data):
    _, train, _, x_train, _ = data
    imp = clf.DecisionTree(3, 10).fit(x_train, train.target).feature_importance()
    assert imp.sum() == pytest.approx(1.0)
    assert clf.DecisionTree(3, 10).fit(x_train, train.target).rules()
