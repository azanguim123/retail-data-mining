# 🛒 Retail Data Mining – Market Basket, Customer Segmentation & Repeat-Purchase Prediction

[![CI](https://github.com/azanguim123/retail-data-mining/actions/workflows/ci.yml/badge.svg)](https://github.com/azanguim123/retail-data-mining/actions/workflows/ci.yml)

Data mining on the **Superstore** orders (9,800 order lines, 4,922 orders, 17 sub-categories, 2015–2018),
the same real dataset as my [sales-analytics-dashboard](https://github.com/azanguim123/sales-analytics-dashboard).

| Step | Question | Method |
|---|---|---|
| 1 – Market basket | Which sub-categories are bought together? Can that drive cross-selling? | Apriori from scratch → association rules → χ² test per pair + Benjamini–Hochberg correction |
| 2 – Segmentation | Which groups of customers should marketing treat differently? | RFM features → k-means from scratch (k-means++) → silhouette, stability (ARI), comparison with RFM scores |
| 3 – Classification | Can we predict which customers will order again in the next 6 months? | Point-in-time features → CART decision tree from scratch → stratified CV, temporal validation, baselines, sklearn benchmarks, positive control |

### Overall conclusion

The three analyses agree: in this dataset **purchases behave as if they were random** – sub-categories are
bought independently (step 1), customers form a continuum rather than clear groups (step 2), and past behaviour
does not predict the next purchase (step 3, AUC ≈ 0.5 for every model, while the same pipeline finds a planted
signal with AUC 0.88). The Superstore sample is most likely synthetic. The methods, tests and safeguards are
the deliverable here; applied to real transaction data they would show whether there is signal to exploit.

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
│   └── run_classification.py    # step 3: CV, temporal test, baselines, benchmarks, positive control
├── reports/
│   ├── frequent_itemsets.csv, association_rules.csv, pair_tests.csv
│   ├── customer_segments.csv, segment_profiles.csv, choose_k.csv
│   ├── classification_cv.csv, classification_test.csv, decision_tree_rules.txt
│   └── figures/
├── tests/                       # Apriori vs brute force, χ², BH, k-means, silhouette/ARI, tree = sklearn, AUC, leakage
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
pytest -q
```

## 🗺️ Roadmap

- [x] Step 1 – Market basket analysis (Apriori from scratch, rules, statistical validation)
- [x] Step 2 – Customer segmentation: RFM features + k-means from scratch, silhouette, stability, segment actions
- [x] Step 3 – Classification: repeat-purchase prediction with a decision tree from scratch, CV, temporal validation, positive control
- [ ] Step 4 – Apply the same pipeline to real transaction data (e.g. UCI *Online Retail II*) to compare with this synthetic sample

---

## 👨‍💻 Author

Larry Nelson Azanguim Ndongmo
