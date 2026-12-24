"""Retail data mining explorer: browse the committed results of steps 1–4 (no raw data needed).

Run:  streamlit run streamlit_app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import app_data as ad  # noqa: E402

REPO = "https://github.com/azanguim123/retail-data-mining"
SECTIONS = ["Market basket", "Customer segments", "Repeat purchase"]
METRIC_NAMES = {"balanced_accuracy": "Balanced accuracy", "f1": "F1", "roc_auc": "ROC AUC"}

st.set_page_config(page_title="Retail data mining explorer", page_icon=":material/shopping_cart:",
                   layout="wide")


@st.cache_data(show_spinner="Loading results…")
def load(name: str) -> ad.Bundle:
    return ad.load_bundle(name)


def hbar(df: pd.DataFrame, x: str, y: str, alt: str, x_name: str, mark: float | None = None,
         mark_label: str = "", fmt: str | None = None) -> None:
    """Horizontal bars, largest on top, optional reference line."""
    series = {"type": "bar", "encode": {"x": x, "y": y}, "name": x_name}
    if mark is not None:
        series["markLine"] = {"symbol": "none", "data": [{"xAxis": mark, "name": mark_label}],
                              "label": {"formatter": "{b}", "position": "start"}}
    if fmt:
        series["label"] = {"show": True, "position": "right", "formatter": fmt}
    st.echarts_chart(
        {
            "dataset": {"source": df[[y, x]]},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": 8, "right": 48, "top": 24 if mark is not None else 8, "bottom": 28, "containLabel": True},
            "xAxis": {"type": "value", "name": x_name, "nameLocation": "middle", "nameGap": 26},
            "yAxis": {"type": "category", "inverse": True, "axisLabel": {"width": 260, "overflow": "truncate"}},
            "series": [series],
        },
        height=60 + 26 * len(df),
        alt=alt,
    )


# ---------------------------------------------------------------- header + filters
st.title("Retail data mining explorer", anchor=False)
st.caption(f"Apriori, k-means and a decision tree written from scratch, applied to two retail datasets. "
           f"Code, tests and method: [{REPO.removeprefix('https://')}]({REPO})")

with st.container(horizontal=True, vertical_alignment="center"):
    dataset = st.segmented_control("Dataset", list(ad.DATASETS), default="Online Retail II", required=True,
                                   key="dataset", bind="query-params", label_visibility="collapsed")
    section = st.segmented_control("Analysis", SECTIONS, default="Market basket",
                                   required=True, key="section", bind="query-params",
                                   label_visibility="collapsed")

info = ad.DATASETS[dataset]
data = load(dataset)
if dataset == "Superstore":
    st.info(info.note, title="Control dataset", icon=":material/science:")
else:
    st.caption(info.note)

# ---------------------------------------------------------------- 1. market basket
if section == "Market basket":
    kpi = ad.basket_kpis(data.rules, data.pairs)
    with st.container(horizontal=True):
        st.metric("Association rules", f"{kpi['rules']:,}", border=True,
                  help="Rules with support and confidence above the thresholds of the analysis")
        st.metric("Strongest lift", f"{kpi['max_lift']:.1f}×", border=True,
                  help="How many times more often the items are bought together than if they were independent")
        st.metric(f"{info.item_kind.capitalize()} pairs tested", f"{kpi['pairs_tested']:,}", border=True)
        st.metric("Pairs significantly together", f"{kpi['pairs_positive']:,}", border=True,
                  help="χ² test with Benjamini–Hochberg correction, q < 0.05 and lift > 1")
        st.metric("Pairs significantly apart", f"{kpi['pairs_negative']:,}", border=True,
                  help="q < 0.05 and lift < 1: bought together less often than chance")

    items = sorted(set(data.pairs["name_a"]) | set(data.pairs["name_b"]))
    strongest = data.pairs.loc[data.pairs["lift"].idxmax(), "name_a"]
    left, right = st.columns([3, 2])
    with left.card(f"What is bought with this {info.item_kind}?", icon=":material/link:",
                   caption="Every frequent pair that contains it, strongest lift first"):
        item = st.selectbox(info.item_kind.capitalize(), items, index=items.index(strongest), key="item")
        partners = ad.partners(data.pairs, item)
        top = partners.head(10)
        hbar(top, "lift", "partner", x_name="Lift", mark=1, mark_label="chance",
             alt=f"Top partners of {item} by lift, the strongest at {top['lift'].iloc[0]:.1f} times chance")
        st.dataframe(
            partners, hide_index=True, height=260,
            column_config={
                "partner": st.column_config.TextColumn("Bought with", pinned=True),
                "observed": st.column_config.NumberColumn("Orders with both", format="%,d"),
                "expected": st.column_config.NumberColumn("Expected if independent", format="%.1f"),
                "lift": st.column_config.NumberColumn("Lift", format="%.2f"),
                "q_value": st.column_config.NumberColumn("q-value", format="%.2g"),
                "significant": st.column_config.CheckboxColumn("Significant (q < 0.05)"),
            },
            alt=f"All tested partners of {item} with counts, lift and significance",
        )
    with right.card("How to read it", icon=":material/info:", caption="Definitions used throughout"):
        st.markdown(
            "- **Support**: share of orders that contain the items.\n"
            "- **Confidence** of A → B: share of orders with A that also contain B.\n"
            "- **Lift**: confidence divided by the support of B. 1 means no link; "
            "above 1 the items attract each other.\n"
            "- **q-value**: p-value of the χ² test corrected for the number of pairs tested "
            "(Benjamini–Hochberg)."
        )
        if dataset == "Online Retail II":
            st.markdown(
                "Orders contain 15 products on median, so almost any two popular products co-occur more "
                "than chance: 95 % of pairs are significant. **Look at the lift**, not only at significance: "
                "lifts above 10 (matching teacups, lunch boxes, bags in several colours) are the real "
                "cross-selling candidates."
            )
        else:
            st.markdown(
                "Lifts stay between 0.77 and 1.20 and no positive pair survives the correction: "
                "the rules here reflect popularity, not affinity."
            )

    with st.card("Association rules", icon=":material/rule:",
                 caption="Filter the rules found by Apriori"):
        with st.container(horizontal=True):
            min_lift = st.slider("Minimum lift", 0.0, float(data.rules["lift"].max().round(1)), 0.0, 0.1,
                                 key="min_lift")
            min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05, format="percent", key="min_conf")
        rules = data.rules[(data.rules["lift"] >= min_lift) & (data.rules["confidence"] >= min_conf)]
        st.caption(f"{len(rules)} of {len(data.rules)} rules")
        st.dataframe(
            rules, hide_index=True,
            column_config={
                "if_bought": st.column_config.TextColumn("If the order contains"),
                "then_also": st.column_config.TextColumn("…it also contains"),
                "count": st.column_config.NumberColumn("Orders", format="%,d"),
                "support": st.column_config.NumberColumn("Support", format="percent"),
                "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1,
                                                              format="percent"),
                "lift": st.column_config.NumberColumn("Lift", format="%.2f"),
            },
            alt="Association rules with support, confidence and lift",
        )

# ---------------------------------------------------------------- 2. segments
elif section == "Customer segments":
    prof = data.profiles
    champions = prof.set_index("segment").loc["Champions"]
    best_k = data.choose_k.loc[data.choose_k["silhouette"].idxmax()]
    k4 = data.choose_k.set_index("k").loc[4, "silhouette"]
    with st.container(horizontal=True):
        st.metric("Customers", f"{int(prof['customers'].sum()):,}", border=True)
        st.metric("Segments (k)", "4", border=True, help="k-means with k-means++ initialisation, 10 restarts")
        st.metric("Silhouette at k = 4", f"{k4:.2f}", border=True,
                  help=f"Best value {best_k['silhouette']:.2f} at k = {int(best_k['k'])}; "
                       "k = 4 is kept because it gives actionable groups")
        st.metric("Champions: share of customers", f"{champions['share_customers']:.0%}", border=True)
        st.metric("Champions: share of revenue", f"{champions['revenue_share']:.0%}", border=True)

    left, right = st.columns([3, 2])
    with left.card("Customers vs revenue by segment", icon=":material/bar_chart:",
                   caption="Share of all customers and of total revenue"):
        shares = prof[["segment", "share_customers", "revenue_share"]].rename(
            columns={"share_customers": "Customers", "revenue_share": "Revenue"})
        st.echarts_chart(
            {
                "dataset": {"source": shares},
                "legend": {},
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "axisLabel": {"formatter": "percent"}},
                "series": [{"type": "bar", "name": "Customers", "encode": {"x": "segment", "y": "Customers"}},
                           {"type": "bar", "name": "Revenue", "encode": {"x": "segment", "y": "Revenue"}}],
            },
            height=320,
            alt=f"Champions are {champions['share_customers']:.0%} of customers but "
                f"{champions['revenue_share']:.0%} of revenue",
        )
    with right.card("Choosing k", icon=":material/tune:", caption="Mean silhouette for k = 2 … 8"):
        ks = data.choose_k.assign(k=data.choose_k["k"].astype(str))
        st.echarts_chart(
            {
                "dataset": {"source": ks[["k", "silhouette"]]},
                "tooltip": {"trigger": "axis", "valueFormatter": "%.3f"},
                "xAxis": {"type": "category", "name": "k", "nameLocation": "middle", "nameGap": 26},
                "yAxis": {"type": "value", "min": 0},
                "series": [{"type": "line", "name": "Silhouette", "encode": {"x": "k", "y": "silhouette"},
                            "markLine": {"symbol": "none", "data": [{"xAxis": "4", "name": "chosen"}],
                                         "label": {"formatter": "{b}"}}}],
            },
            height=320,
            alt=f"Silhouette by number of clusters, {k4:.2f} at the chosen k = 4",
        )

    with st.card("Segment profiles and actions", icon=":material/campaign:",
                 caption="Medians per segment"):
        cur = info.currency
        st.dataframe(
            prof, hide_index=True,
            column_config={
                "segment": st.column_config.TextColumn("Segment", pinned=True),
                "customers": st.column_config.NumberColumn("Customers", format="%,d"),
                "share_customers": st.column_config.NumberColumn("Share of customers", format="percent"),
                "recency_median": st.column_config.NumberColumn("Days since last order", format="%d"),
                "frequency_median": st.column_config.NumberColumn("Orders", format="%d"),
                "monetary_median": st.column_config.NumberColumn("Sales", format=f"{cur}%,.0f"),
                "revenue_share": st.column_config.ProgressColumn("Share of revenue", min_value=0, max_value=1,
                                                                 format="percent"),
                "action": st.column_config.TextColumn("Suggested action", width="large"),
            },
            alt="Median recency, frequency and sales per segment with the suggested marketing action",
        )

    with st.card("Customer lookup", icon=":material/person_search:",
                 caption="RFM values, RFM quintile scores and assigned segment"):
        with st.container(horizontal=True, vertical_alignment="bottom"):
            chosen = st.pills("Segments", ad.SEGMENT_ORDER, selection_mode="multi", key="segments")
            query = st.text_input("Customer ID", placeholder="e.g. 12347", key="customer")
        customers = data.customers
        if chosen:
            customers = customers[customers["segment"].isin(chosen)]
        if query:
            customers = customers[customers["Customer ID"].str.contains(query.strip(), case=False, regex=False)]
        st.caption(f"{len(customers):,} customers" + (f" in {', '.join(chosen)}" if chosen else ""))
        st.dataframe(
            customers, hide_index=True, height=320,
            column_config={
                "recency": st.column_config.NumberColumn("Days since last order"),
                "frequency": st.column_config.NumberColumn("Orders"),
                "monetary": st.column_config.NumberColumn("Sales", format=f"{info.currency}%,.2f"),
                "RFM": st.column_config.TextColumn("RFM score"),
                "segment": st.column_config.TextColumn("Segment"),
            },
            alt="Customers with their RFM values and segment",
        )

# ---------------------------------------------------------------- 3. repeat purchase
else:
    test = data.test
    tree = test[test["model"].str.startswith("Decision tree")].iloc[0]
    baselines = test[test["model"].str.startswith("Baseline")]
    best_base = baselines.loc[baselines["roc_auc"].idxmax()]
    st.markdown(f"**Target:** the customer {info.horizon}. Models are trained on one year and tested on the "
                "next (temporal validation), so no information from the future leaks into the features.")
    with st.container(horizontal=True):
        st.metric("Decision tree – test AUC", f"{tree['roc_auc']:.3f}", border=True,
                  help="Area under the ROC curve: 0.5 = random ranking, 1 = perfect")
        st.metric("Best model – test AUC", f"{test['roc_auc'].max():.3f}", border=True,
                  help=test.loc[test['roc_auc'].idxmax(), "model"])
        st.metric("Best simple baseline – AUC", f"{best_base['roc_auc']:.3f}", border=True,
                  help=best_base["model"])
        st.metric("Tree – balanced accuracy", f"{tree['balanced_accuracy']:.3f}", border=True)

    left, right = st.columns(2)
    with left.card("Test AUC by model", icon=":material/leaderboard:",
                   caption="Same features, same temporal split"):
        hbar(test.sort_values("roc_auc", ascending=False), "roc_auc", "model", x_name="ROC AUC",
             mark=0.5, mark_label="random", fmt="%.3f",
             alt=f"Every model reaches a test AUC near {tree['roc_auc']:.2f}, "
                 "the simple recency baseline included" if dataset == "Online Retail II"
             else "Every model stays near AUC 0.5, the level of random ranking")
    with right.card("Cross-validated AUC by tree depth", icon=":material/account_tree:",
                    caption="Stratified 5-fold CV on the training year"):
        cv = data.cv.assign(max_depth=data.cv["max_depth"].astype(str))
        st.echarts_chart(
            {
                "dataset": {"source": cv[["max_depth", "roc_auc_mean"]]},
                "tooltip": {"trigger": "axis", "valueFormatter": "%.3f"},
                "xAxis": {"type": "category", "name": "Maximum depth", "nameLocation": "middle", "nameGap": 26},
                "yAxis": {"type": "value", "min": 0.4, "max": 0.8},
                "series": [{"type": "line", "name": "Mean AUC", "encode": {"x": "max_depth", "y": "roc_auc_mean"}}],
            },
            height=60 + 26 * len(test),
            alt="Cross-validated AUC by depth, flat after depth 3" if dataset == "Online Retail II"
            else "Cross-validated AUC by depth, around 0.5 at every depth",
        )

    with st.card("All test metrics", icon=":material/table:"):
        st.dataframe(
            test, hide_index=True,
            column_config={c: st.column_config.NumberColumn(METRIC_NAMES.get(c, c.capitalize()), format="%.3f")
                           for c in test.columns if c != "model"} | {
                "model": st.column_config.TextColumn("Model", pinned=True)},
            alt="Accuracy, balanced accuracy, precision, recall, F1 and AUC of each model on the test year",
        )

    if data.importance is not None:
        with st.card("What drives the tree", icon=":material/insights:",
                     caption="Share of the impurity reduction per feature"):
            imp = data.importance.sort_values("importance", ascending=False)
            hbar(imp, "importance", "feature", x_name="Importance", fmt="percent",
                 alt=f"{imp['feature'].iloc[0]} carries {imp['importance'].iloc[0]:.0%} of the tree's importance")

    with st.expander("Decision tree rules (from scratch CART)", icon=":material/code:"):
        st.code(data.tree_rules, language=None)

if data.cleaning and section == "Market basket":
    with st.expander("How the raw data was cleaned", icon=":material/cleaning_services:"):
        st.table({k[0].upper() + k[1:]: f"{v:,}" for k, v in data.cleaning.items()}, border="horizontal",
                 width="content", alt="Rows removed at each cleaning step")
