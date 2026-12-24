# 🛒 Retail Data Mining – Market Basket Analysis & Customer Segmentation

[![CI](https://github.com/azanguim123/retail-data-mining/actions/workflows/ci.yml/badge.svg)](https://github.com/azanguim123/retail-data-mining/actions/workflows/ci.yml)

Data mining on the **Superstore** orders (9,800 order lines, 4,922 orders, 17 sub-categories, 2015–2018),
the same real dataset as my [sales-analytics-dashboard](https://github.com/azanguim123/sales-analytics-dashboard).

| Step | Question | Method |
|---|---|---|
| 1 – Market basket | Which sub-categories are bought together? Can that drive cross-selling? | Apriori from scratch → association rules → χ² test per pair + Benjamini–Hochberg correction |
| 2 – Segmentation | Which groups of customers should marketing treat differently? | RFM features → k-means from scratch (k-means++) → silhouette, stability (ARI), comparison with RFM scores |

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

Apriori keeps the search small with the *downward-closure* property: every subset of a frequent itemset is
frequent, so a candidate k-itemset is counted only if all its (k−1)-subsets are frequent.
Reference: J. Cleve, *Data Mining* (De Gruyter), ch. 6 Cluster-Analyse, ch. 7 Assoziationsanalyse, ch. 9 Bewertung.

---

## 📂 Project Structure

```
retail-data-mining/
├── data/superstore.csv          # raw dataset (public Superstore sample)
├── src/
│   ├── basket.py                # transactions, Apriori, rules, χ² + BH tests, lift matrix
│   ├── run_basket.py            # step 1: writes reports/ and figures
│   ├── segmentation.py          # RFM, k-means++, silhouette, ARI, segment profiles and names
│   └── run_segmentation.py      # step 2: writes reports/ and figures
├── reports/
│   ├── frequent_itemsets.csv, association_rules.csv, pair_tests.csv
│   ├── customer_segments.csv, segment_profiles.csv, choose_k.csv
│   └── figures/
├── tests/                       # Apriori vs brute force, χ², BH, k-means on known blobs, silhouette/ARI by hand
└── requirements.txt
```

## ▶️ How to Run

```bash
git clone https://github.com/azanguim123/retail-data-mining
cd retail-data-mining
pip install -r requirements.txt
python src/run_basket.py         # step 1
python src/run_segmentation.py   # step 2
pytest -q
```

## 🗺️ Roadmap

- [x] Step 1 – Market basket analysis (Apriori from scratch, rules, statistical validation)
- [x] Step 2 – Customer segmentation: RFM features + k-means from scratch, silhouette, stability, segment actions
- [ ] Step 3 – Classification: predict repeat purchase of a segment with a decision tree, evaluation (cross-validation, confusion matrix)

---

## 👨‍💻 Author

Larry Nelson Azanguim Ndongmo
