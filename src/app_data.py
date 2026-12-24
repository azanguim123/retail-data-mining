"""Load the committed reports for the Streamlit app (no raw data needed, no Streamlit import)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REPORTS = Path(__file__).resolve().parents[1] / "reports"

ACTIONS = {
    "Champions": "Loyalty programme, early access, account manager for the biggest accounts",
    "Recent active": "Onboarding to a second category, cross-sell popular add-ons, ask for reviews",
    "Fading": "Win-back campaign before they lapse: reminder + time-limited offer",
    "Lost / low value": "Low-cost reactivation e-mail only; do not spend sales time",
}
SEGMENT_ORDER = ["Champions", "Recent active", "Fading", "Lost / low value"]


@dataclass(frozen=True)
class DatasetInfo:
    label: str
    folder: Path
    pair_file: str
    item_kind: str          # what one basket item is
    currency: str
    horizon: str            # repeat-purchase target, in words
    note: str


DATASETS = {
    "Online Retail II": DatasetInfo(
        label="Online Retail II",
        folder=REPORTS / "online_retail",
        pair_file="pair_tests_frequent_items.csv",
        item_kind="product",
        currency="£",
        horizon="orders again in the next 3 months (Sep–Nov), features up to 31 Aug",
        note="Real transactions of a UK online gift retailer, Dec 2009 – Dec 2011 "
             "(UCI, CC BY 4.0): 39,516 orders, 5,852 customers after cleaning.",
    ),
    "Superstore": DatasetInfo(
        label="Superstore",
        folder=REPORTS,
        pair_file="pair_tests.csv",
        item_kind="sub-category",
        currency="$",
        horizon="orders again in the next 6 months, features up to the cutoff date",
        note="Public Superstore sample, 2015–2018: 4,922 orders, 793 customers. "
             "Purchases behave as if random (likely synthetic data), so expect no signal here.",
    ),
}


@dataclass
class Bundle:
    rules: pd.DataFrame
    pairs: pd.DataFrame
    profiles: pd.DataFrame
    customers: pd.DataFrame
    choose_k: pd.DataFrame
    cv: pd.DataFrame
    test: pd.DataFrame
    tree_rules: str
    importance: pd.DataFrame | None
    cleaning: dict | None


def _names(info: DatasetInfo) -> dict[str, str]:
    path = info.folder / "item_names.csv"
    if not path.exists():
        return {}
    names = pd.read_csv(path, dtype=str)
    return dict(zip(names["item"], names["name"]))


def load_rules(info: DatasetInfo) -> pd.DataFrame:
    rules = pd.read_csv(info.folder / "association_rules.csv", dtype={"antecedent": str, "consequent": str})
    if "antecedent_name" not in rules:
        rules["antecedent_name"] = rules["antecedent"]
        rules["consequent_name"] = rules["consequent"]
    cols = ["antecedent_name", "consequent_name", "count", "support", "confidence", "lift"]
    return (rules[cols].rename(columns={"antecedent_name": "if_bought", "consequent_name": "then_also"})
            .sort_values("lift", ascending=False, ignore_index=True))


def load_pairs(info: DatasetInfo) -> pd.DataFrame:
    pairs = pd.read_csv(info.folder / info.pair_file, dtype={"item_a": str, "item_b": str})
    names = _names(info)
    pairs["name_a"] = [names.get(c, c) for c in pairs["item_a"]]
    pairs["name_b"] = [names.get(c, c) for c in pairs["item_b"]]
    return pairs


def partners(pairs: pd.DataFrame, item: str) -> pd.DataFrame:
    """Every pair that contains `item` (a display name), seen from that item, strongest lift first."""
    a = pairs[pairs["name_a"] == item].assign(partner=lambda d: d["name_b"])
    b = pairs[pairs["name_b"] == item].assign(partner=lambda d: d["name_a"])
    out = pd.concat([a, b], ignore_index=True)
    out["significant"] = out["q_value"] < 0.05
    return (out[["partner", "observed", "expected", "lift", "q_value", "significant"]]
            .sort_values("lift", ascending=False, ignore_index=True))


def basket_kpis(rules: pd.DataFrame, pairs: pd.DataFrame) -> dict:
    sig = pairs[pairs["q_value"] < 0.05]
    return {
        "rules": len(rules),
        "max_lift": float(rules["lift"].max()) if len(rules) else float("nan"),
        "pairs_tested": len(pairs),
        "pairs_positive": int((sig["lift"] > 1).sum()),
        "pairs_negative": int((sig["lift"] < 1).sum()),
    }


def load_profiles(info: DatasetInfo) -> pd.DataFrame:
    prof = pd.read_csv(info.folder / "segment_profiles.csv")
    if "action" not in prof:
        prof["action"] = prof["segment"].map(ACTIONS)
    order = {s: i for i, s in enumerate(SEGMENT_ORDER)}
    return prof.sort_values("segment", key=lambda s: s.map(order), ignore_index=True)


def load_bundle(name: str) -> Bundle:
    info = DATASETS[name]
    summary_path = info.folder / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
    importance = None
    if summary and "tree_importance" in summary.get("classification", {}):
        importance = (pd.Series(summary["classification"]["tree_importance"], name="importance")
                      .rename_axis("feature").reset_index())
    return Bundle(
        rules=load_rules(info),
        pairs=load_pairs(info),
        profiles=load_profiles(info),
        customers=pd.read_csv(info.folder / "customer_segments.csv", dtype={"Customer ID": str}),
        choose_k=pd.read_csv(info.folder / "choose_k.csv"),
        cv=pd.read_csv(info.folder / "classification_cv.csv"),
        test=pd.read_csv(info.folder / "classification_test.csv"),
        tree_rules=(info.folder / "decision_tree_rules.txt").read_text(encoding="utf-8"),
        importance=importance,
        cleaning=summary.get("cleaning") if summary else None,
    )
