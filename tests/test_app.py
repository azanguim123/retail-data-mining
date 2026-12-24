"""Streamlit app: loaders (plain pytest) and every view renders without error (AppTest)."""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app_data as ad

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def test_partners_reads_pairs_from_both_sides():
    pairs = pd.DataFrame({
        "name_a": ["A", "B", "A"], "name_b": ["B", "C", "C"],
        "observed": [5, 3, 1], "expected": [1.0, 2.0, 2.0], "lift": [5.0, 1.5, 0.5],
        "q_value": [0.01, 0.2, 0.04],
    })
    out = ad.partners(pairs, "C")
    assert out["partner"].tolist() == ["B", "A"]            # strongest lift first
    assert out["significant"].tolist() == [False, True]


def test_basket_kpis_split_significant_pairs_by_sign():
    pairs = pd.DataFrame({"lift": [2.0, 0.5, 3.0], "q_value": [0.01, 0.01, 0.5]})
    rules = pd.DataFrame({"lift": [1.2, 2.5]})
    kpi = ad.basket_kpis(rules, pairs)
    assert (kpi["pairs_positive"], kpi["pairs_negative"], kpi["max_lift"]) == (1, 1, 2.5)


@pytest.mark.parametrize("name", list(ad.DATASETS))
def test_bundle_loads_committed_reports(name):
    data = ad.load_bundle(name)
    assert len(data.rules) and len(data.pairs) and len(data.customers)
    assert data.profiles["segment"].tolist() == ad.SEGMENT_ORDER
    assert data.profiles["action"].notna().all()
    if name == "Online Retail II":  # stock codes are replaced by product names from item_names.csv
        assert (data.pairs["name_a"] != data.pairs["item_a"]).all()
        assert (data.pairs["name_b"] != data.pairs["item_b"]).all()


@pytest.mark.parametrize("dataset", list(ad.DATASETS))
@pytest.mark.parametrize("section", ["Market basket", "Customer segments", "Repeat purchase"])
def test_every_view_renders(dataset, section):
    at = AppTest.from_file(APP, default_timeout=30)
    at.query_params["dataset"] = dataset
    at.query_params["section"] = section
    at.run()
    assert not at.exception
    assert at.metric, "KPI row missing"


def test_rule_filters_and_customer_search():
    at = AppTest.from_file(APP, default_timeout=30).run()
    n_rules = len(at.dataframe[1].value)
    at.slider(key="min_lift").set_value(15.0).run()
    filtered = at.dataframe[1].value
    assert 0 < len(filtered) < n_rules and (filtered["lift"] >= 15).all()

    at.segmented_control(key="section").set_value("Customer segments").run()
    at.pills(key="segments").set_value(["Champions"]).run()
    customers = at.dataframe[1].value
    assert len(customers) and (customers["segment"] == "Champions").all()
    assert not at.exception
