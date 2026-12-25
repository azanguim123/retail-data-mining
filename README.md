# 🛒 Retail Data Mining – Market Basket, Customer Segmentation & Repeat-Purchase Prediction

[![CI](https://github.com/azanguim123/retail-data-mining/actions/workflows/ci.yml/badge.svg)](https://github.com/azanguim123/retail-data-mining/actions/workflows/ci.yml)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://retail-data-mining-bysjs3xrtfhnapmiufe7mn.streamlit.app/)

**▶ Live demo: [explore the rules, segments and models online](https://retail-data-mining-bysjs3xrtfhnapmiufe7mn.streamlit.app/)** – no installation needed.

Data mining on the **Superstore** orders (9,800 order lines, 4,922 orders, 17 sub-categories, 2015–2018),
the same real dataset as my [sales-analytics-dashboard](https://github.com/azanguim123/sales-analytics-dashboard).

| Step | Question | Method |
|---|---|---|
| 1 – Market basket | Which sub-categories are bought together? Can that drive cross-selling? | Apriori from scratch → association rules → χ² test per pair + Benjamini–Hochberg correction |
| 2 – Segmentation | Which groups of customers should marketing treat differently? | RFM features → k-means from scratch (k-means++) → silhouette, stability (ARI), comparison with RFM scores |
| 3 – Classification | Can we predict which customers will order again in the next 6 months? | Point-in-time features → CART decision tree from scratch → stratified CV, temporal validation, baselines, sklearn benchmarks, positive control |
| 4 – Real data | Does the same pipeline find signal in real transactions? | Steps 1–3 re-run on **UCI Online Retail II** (1 M order lines, 2009–2011) |
| 5 – Interactive app | Can someone explore the results without running code? | **Streamlit** explorer over the committed reports (section *Interactive app* below) |

### Overall conclusion

| Same pipeline on… | Superstore (steps 1–3) | Online Retail II – real data (step 4) |
|---|---|---|
| Association rules | max lift 1.20, **no positive pair significant** | max lift **24.4**, 150 product pairs with lift > 10 |
| Segmentation | silhouette 0.25 (continuum) | silhouette 0.37, local peak at k = 4; top segment = **73 % of revenue** |
| Repeat-purchase prediction | AUC ≈ 0.50 for every model | AUC **0.76–0.78** for every model |

On Superstore, **purchases behave as if they were random**: the sample is most likely synthetic, and the
safeguards (significance tests, positive control) stop the pipeline from reporting patterns that are not there.
On real transactions, the **same code** finds strong, interpretable patterns. Both results matter: the pipeline
reports signal when it exists and does not invent it when it does not.

The algorithms are written from scratch (NumPy / pandas only) and tested against brute force and hand-computed values.

---

## 🔍 Step 1 – Market basket analysis

| | |
|---|---|
| Orders with ≥ 2 sub-categories | 2,299 of 4,922 (46.7 %) |
| Frequent itemsets (support ≥ 1 %) | 67 (up to 3 items) |
| Rules (confidence ≥ 20 %) | 27, **lift 0.77 – 1.20** |
| Pairs tested | 136 – median lift **0.96** |
| Significant pairs (q < 0.05) | **2, both negative**: Art + Binders (lift 0.77), Binders + Chairs (lift 0.77) |

**What it means**

1. **No sub-category pair is bought together more often than chance** once multiple testing is taken into account.
   The "best" rules (e.g. *Paper, Phones → Binders*, confidence 31 %) only reflect that Binders and Paper are in
   26 % and 24 % of all orders: their lift stays close to 1.
2. Two pairs are bought together **less** often than expected (Art + Binders, Binders + Chairs).
3. Strong colours on rare items (Copiers, Machines, Supplies) rest on a handful of orders and do not survive the test.

**Recommendations**

- Do not build "frequently bought together" bundles from these rules: they would be popularity, not affinity.
- Use popular add-ons (Binders, Paper) as generic suggestions at checkout instead.
- Collect richer data (product views, sessions, real customer baskets) before investing in a recommender:
  this public dataset shows no exploitable co-purchase pattern at sub-category level, and individual products
  are almost never bought together twice (max 2 orders for any product pair).

<p align="center">
  <img src="reports/figures/lift_heatmap.png" width="620"/>
</p>
<p align="center">
  <img src="reports/figures/top_rules.png" width="560"/>
  <img src="reports/figures/item_support.png" width="440"/>
</p>

---

## 👥 Step 2 – Customer segmentation (RFM + k-means)

Each of the 793 customers is described by **Recency** (days since last order), **Frequency** (orders) and
**Monetary** value (total sales). The features are log-transformed (long right tails) and standardised, then
clustered with k-means (k-means++ initialisation, 10 restarts).

| Segment | Customers | Median recency | Median orders | Median sales | Revenue share | Action |
|---|---|---|---|---|---|---|
| **Champions** | 233 (29 %) | 72 days | 9 | 3,984 $ | **51 %** | Loyalty programme, early access, account manager for the biggest accounts |
| **Recent active** | 199 (25 %) | 20 days | 7 | 2,254 $ | 24 % | Second-category onboarding, cross-sell popular add-ons, ask for reviews |
| **Fading** | 274 (35 %) | 153 days | 5 | 1,575 $ | 24 % | Win-back campaign before they lapse: reminder + time-limited offer |
| **Lost / low value** | 87 (11 %) | 300 days | 2 | 321 $ | 2 % | Low-cost reactivation e-mail only |

**How reliable is it?**

- **Choice of k:** the silhouette is highest for k = 2 (0.35, a trivial good/bad split) and flat at ≈ 0.25 for
  k = 3–5. k = 4 is kept because it gives segments marketing can act on. A silhouette of 0.25 means the customers
  form a **continuum**: the segments are useful zones of it, not natural, sharply separated groups.
- **Stability:** re-running with 5 other random seeds gives the same partition (adjusted Rand index 0.97–0.99).
- **Consistency with rule-based RFM:** 198 of the 199 "Recent active" customers have a recency quintile score
  of 4–5; 50 of the 87 "Lost" customers have the lowest score.
- **Business reading:** 29 % of customers bring half of the revenue, and the **Fading** segment (35 % of customers,
  24 % of revenue) is the main lever: it is large, still valuable and slipping away.

<p align="center">
  <img src="reports/figures/segment_profiles.png" width="900"/>
  <img src="reports/figures/segment_scatter.png" width="900"/>
  <img src="reports/figures/choose_k.png" width="700"/>
</p>

---

## 🎯 Step 3 – Repeat-purchase prediction (decision tree)

**Setup – no data leakage, evaluated on the future**

| | Features computed from orders up to | Label: ordered in | Customers | Positive rate |
|---|---|---|---|---|
| Train | 31.12.2016 | Jan–Jun 2017 | 730 | 43.2 % |
| Test | 31.12.2017 | Jan–Jun 2018 | 782 | 54.5 % |

Features: recency, frequency, monetary, average order value, tenure, orders and sales in the last 180 days,
number of sub-categories, segment and region (one-hot). The same 6-month season is used for both windows.
The tree depth is chosen by 5-fold stratified cross-validation on the training cohort only.

**Results on the 2018 test cohort**

| Model | ROC AUC | Balanced accuracy |
|---|---|---|
| Baseline: majority class | 0.50 | 0.50 |
| Baseline: ordered in the last 120 days | 0.53 | 0.52 |
| Decision tree (from scratch, depth 1 chosen by CV) | 0.50 | 0.50 |
| Logistic regression (sklearn) | 0.48 | 0.48 |
| Random forest (sklearn) | 0.50 | 0.50 |
| Gradient boosting (sklearn) | 0.48 | 0.48 |
| **Positive control** – synthetic label driven by recency + 10 % noise | **0.88** | **0.88** |

**What it means**

- No model beats chance: whether a customer orders in the next six months does not depend on their history in
  this dataset. Cross-validation already shows it (AUC 0.45–0.50 for every depth), so the tree stays at depth 1
  and predicts the training majority.
- It is **not a bug**: the from-scratch tree gives the same predictions as scikit-learn's `DecisionTreeClassifier`
  (tested), stronger models do no better, and the **positive control** – a label that truly depends on recency –
  is recovered with AUC 0.88 (≈ 0.90 is the maximum with 10 % label noise).
- The base rate drifts from 43 % to 55 % between the two windows (business growth), another reason to validate on
  a later period instead of a random split.

<p align="center">
  <img src="reports/figures/classification_test_auc.png" width="680"/>
</p>
<p align="center">
  <img src="reports/figures/classification_cv.png" width="640"/>
  <img src="reports/figures/classification_confusion.png" width="330"/>
</p>

---

## 🌍 Step 4 – The same pipeline on real transactions (Online Retail II)

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) contains all transactions of a
UK online gift-ware retailer (many customers are wholesalers) from 01.12.2009 to 09.12.2011.

**Cleaning** (`src/datasets.py`, every rule logged and unit-tested)

| Rule | Rows removed |
|---|---|
| Duplicate rows (the two Excel sheets overlap in December 2010) | 34,335 |
| Cancellations (invoice starting with "C") | 19,104 |
| Quantity ≤ 0 or price ≤ 0 | 6,019 |
| Non-product codes (postage, bank charges, manual adjustments, vouchers) | 4,575 |
| **Clean order lines** | **1,003,338** (39,516 orders, 4,724 products) |

Lines without a customer id (226,761) are kept for basket analysis and left out of the customer analyses
(5,852 customers).

**1 · Market basket (product level)** – support ≥ 2 % (≈ 790 orders), confidence ≥ 30 %: 266 frequent
products, 101 rules, lift 3.0–24.4. The strongest rules are **colour or design variants of the same product**
bought together: Regency teacups (pink → green: confidence 84 %, lift 24), Bakelike alarm clocks, Dolly Girl /
Spaceboy lunch boxes, Charlotte bags, ceramic trinket boxes.
→ *Action:* sell these as sets ("complete the collection") and show the sister variants on the product page.

*Caveat:* 95 % of pairs of frequent products are "significant" under the χ² test, with a median lift of 2.5.
The test assumes all baskets are alike, but wholesale orders contain dozens of products, so almost everything
co-occurs more than in an "average" basket. With such data, rank by lift and confidence rather than by p-value.

**2 · Segmentation (RFM + k-means, k = 4)** – silhouette 0.37 (local peak at k = 4), stable (ARI ≥ 0.99):

| Segment | Customers | Median recency | Median orders | Median sales | Revenue share |
|---|---|---|---|---|---|
| **Champions** | 1,180 (20 %) | 16 days | 13 | £4,908 | **73 %** |
| **Recent active** | 1,247 (21 %) | 24 days | 3 | £716 | 6 % |
| **Fading** | 1,457 (25 %) | 181 days | 5 | £1,457 | 17 % |
| **Lost / low value** | 1,968 (34 %) | 401 days | 1 | £277 | 4 % |

→ A fifth of the customers make three quarters of the revenue: protect the Champions (account management,
volume pricing) and turn the many one-off "Recent active" buyers into repeat customers.

**3 · Repeat purchase in Sep–Nov (pre-Christmas season)** – train: customers known at 31.08.2010 (58 % ordered
in Sep–Nov 2010); test: customers known at 31.08.2011 (43 % ordered in Sep–Nov 2011).

| Model | ROC AUC | Balanced accuracy |
|---|---|---|
| Baseline: majority class | 0.50 | 0.50 |
| Baseline: ordered in the last 90 days | 0.76 | 0.69 |
| Decision tree (from scratch, depth 4 chosen by CV) | 0.76 | 0.67 |
| Logistic regression (sklearn) | 0.77 | 0.69 |
| Random forest (sklearn) | **0.78** | 0.68 |
| Gradient boosting (sklearn) | 0.76 | 0.68 |

→ Real signal: every model clearly beats chance. Most of it is **recent activity** (orders in the last 180 days
carry 61 % of the tree's importance): a one-line rule "ordered in the last 90 days" is almost as good as the
models, which is a useful, explainable baseline for a marketing team.

<p align="center">
  <img src="reports/online_retail/figures/top_rules.png" width="820"/>
  <img src="reports/online_retail/figures/segment_profiles.png" width="900"/>
  <img src="reports/online_retail/figures/classification_test_auc.png" width="680"/>
</p>

*Data: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository,
https://doi.org/10.24432/C5CG6D – licensed under CC BY 4.0. The data is downloaded by the script and not
redistributed in this repository.*

---

## 🖥️ Interactive app (Streamlit)

`streamlit_app.py` lets anyone browse the results of steps 1–4 for both datasets, with no download and no
retraining: it reads only the CSV/JSON reports committed in `reports/`.

**Live:** https://retail-data-mining-bysjs3xrtfhnapmiufe7mn.streamlit.app/

| View | What you can do |
|---|---|
| Market basket | pick any frequent product (or sub-category) and see what is bought with it: orders with both, expected count, lift, q-value; filter the association rules by lift and confidence |
| Customer segments | customers vs revenue share per segment, silhouette by k, segment profiles with suggested actions, customer lookup by ID or segment |
| Repeat purchase | test AUC of the tree, the baselines and the sklearn models, CV AUC by depth, feature importance, the tree's rules |

The dataset and view are kept in the URL (`?dataset=Superstore&section=Customer+segments`), so a link opens
the same view. The Superstore views carry a note that this dataset is the "no signal" control.

```bash
streamlit run streamlit_app.py
```

<p align="center">
  <img src="reports/figures/app_basket.png" width="820"/>
</p>
<p align="center">
  <img src="reports/figures/app_segments.png" width="820"/>
</p>

It is deployed on [Streamlit Community Cloud](https://share.streamlit.io) from this repository
(branch `main`, file `streamlit_app.py`) and redeploys on every push.

---

## 🧠 Concepts

| Metric | Meaning |
|---|---|
| Support(A ∪ C) | share of orders containing all items of the rule |
| Confidence(A → C) | P(C \| A): share of orders with A that also contain C |
| Lift | confidence / support(C): 1 = independent, > 1 = bought together more than chance |
| Leverage | support(A ∪ C) − support(A)·support(C) |
| q-value | p-value of the χ² test adjusted for the 136 pairs tested (Benjamini–Hochberg, FDR 5 %) |
| k-means | alternates assigning each point to its nearest center and moving centers to the mean of their points |
| Silhouette | (b − a) / max(a, b): a = mean distance to own cluster, b = to the nearest other cluster; 1 = perfect, 0 = overlapping |
| Adjusted Rand index | agreement of two partitions corrected for chance (1 = identical) |
| CART / Gini | the tree picks, at each node, the threshold that most reduces the Gini impurity 2p(1 − p) |
| ROC AUC | probability that a random positive gets a higher score than a random negative (0.5 = chance) |
| Balanced accuracy | mean of recall on positives and on negatives – not fooled by class imbalance |
| Temporal validation | train on an earlier period, test on a later one: the way the model would be used |
| Positive control | plant a known signal in the same pipeline to prove it could detect one |

Apriori keeps the search small with the *downward-closure* property: every subset of a frequent itemset is
frequent, so a candidate k-itemset is counted only if all its (k−1)-subsets are frequent.
Reference: J. Cleve, *Data Mining* (De Gruyter), ch. 5 Klassifikation, ch. 6 Cluster-Analyse, ch. 7 Assoziationsanalyse, ch. 9 Bewertung.

---

## 📂 Project Structure

```
retail-data-mining/
├── data/superstore.csv          # raw dataset (public Superstore sample)
├── src/
│   ├── basket.py                # transactions, Apriori, rules, χ² + BH tests, lift matrix
│   ├── run_basket.py            # step 1: writes reports/ and figures
│   ├── segmentation.py          # RFM, k-means++, silhouette, ARI, segment profiles and names
│   ├── run_segmentation.py      # step 2: writes reports/ and figures
│   ├── classification.py        # point-in-time dataset, CART tree, metrics, ROC AUC, stratified CV
│   ├── run_classification.py    # step 3: CV, temporal test, baselines, benchmarks, positive control
│   ├── datasets.py              # loaders + cleaning (Superstore, Online Retail II download)
│   ├── run_online_retail.py     # step 4: steps 1-3 on Online Retail II
│   └── app_data.py              # step 5: loads the committed reports for the app (no Streamlit import)
├── reports/
│   ├── frequent_itemsets.csv, association_rules.csv, pair_tests.csv
│   ├── customer_segments.csv, segment_profiles.csv, choose_k.csv
│   ├── classification_cv.csv, classification_test.csv, decision_tree_rules.txt
│   ├── online_retail/           # step 4 reports, product names, summary.json and figures
│   └── figures/
├── streamlit_app.py             # step 5: interactive explorer
├── .streamlit/config.toml       # chart colours of the app (same as the figures)
├── tests/                       # Apriori vs brute force, χ², BH, k-means, silhouette/ARI, tree = sklearn, AUC, leakage, app views (AppTest)
└── requirements.txt
```

## ▶️ How to Run

```bash
git clone https://github.com/azanguim123/retail-data-mining
cd retail-data-mining
pip install -r requirements.txt
python src/run_basket.py         # step 1
python src/run_segmentation.py   # step 2
python src/run_classification.py # step 3
python src/run_online_retail.py  # step 4 (downloads 45 MB on first run, ~1 min)
streamlit run streamlit_app.py   # step 5: interactive explorer
pytest -q
```

## 🗺️ Roadmap

- [x] Step 1 – Market basket analysis (Apriori from scratch, rules, statistical validation)
- [x] Step 2 – Customer segmentation: RFM features + k-means from scratch, silhouette, stability, segment actions
- [x] Step 3 – Classification: repeat-purchase prediction with a decision tree from scratch, CV, temporal validation, positive control
- [x] Step 4 – Same pipeline on real transactions (UCI Online Retail II): strong rules, clear segments, AUC 0.76–0.78
- [x] Step 5 – Streamlit explorer of the results (both datasets, shareable URLs, tested with AppTest)
- [x] App deployed on Streamlit Community Cloud: https://retail-data-mining-bysjs3xrtfhnapmiufe7mn.streamlit.app/

---

## 👨‍💻 Author

Larry Nelson Azanguim Ndongmo
