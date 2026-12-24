# 🛒 Retail Data Mining – Market Basket Analysis

[![CI](https://github.com/azanguim123/retail-data-mining/actions/workflows/ci.yml/badge.svg)](https://github.com/azanguim123/retail-data-mining/actions/workflows/ci.yml)

Data mining on the **Superstore** orders (9,800 order lines, 4,922 orders, 17 sub-categories, 2015–2018),
the same real dataset as my [sales-analytics-dashboard](https://github.com/azanguim123/sales-analytics-dashboard).

**Question:** which product sub-categories are bought together, and can that drive cross-selling?

**Method:** Apriori implemented from scratch → association rules (support, confidence, lift, leverage) →
**statistical check** of every pair (χ² test of independence + Benjamini–Hochberg correction), because a rule
with a nice confidence is not evidence of an association.

---

## 🔍 Results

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

## 🧠 Concepts

| Metric | Meaning |
|---|---|
| Support(A ∪ C) | share of orders containing all items of the rule |
| Confidence(A → C) | P(C \| A): share of orders with A that also contain C |
| Lift | confidence / support(C): 1 = independent, > 1 = bought together more than chance |
| Leverage | support(A ∪ C) − support(A)·support(C) |
| q-value | p-value of the χ² test adjusted for the 136 pairs tested (Benjamini–Hochberg, FDR 5 %) |

Apriori keeps the search small with the *downward-closure* property: every subset of a frequent itemset is
frequent, so a candidate k-itemset is counted only if all its (k−1)-subsets are frequent.
Reference: J. Cleve, *Data Mining* (De Gruyter), ch. 7 Assoziationsanalyse and ch. 9 Bewertung.

---

## 📂 Project Structure

```
retail-data-mining/
├── data/superstore.csv          # raw dataset (public Superstore sample)
├── src/
│   ├── basket.py                # transactions, Apriori, rules, χ² + BH tests, lift matrix
│   └── run_basket.py            # runs the analysis, writes reports/ and figures
├── reports/
│   ├── frequent_itemsets.csv
│   ├── association_rules.csv
│   ├── pair_tests.csv
│   └── figures/                 # lift heatmap, top rules, item support
├── tests/test_basket.py         # Apriori vs brute force, metrics by hand, χ², BH
└── requirements.txt
```

## ▶️ How to Run

```bash
git clone https://github.com/azanguim123/retail-data-mining
cd retail-data-mining
pip install -r requirements.txt
python src/run_basket.py     # prints the summary, writes reports/
pytest -q
```

## 🗺️ Roadmap

- [x] Step 1 – Market basket analysis (Apriori from scratch, rules, statistical validation)
- [ ] Step 2 – Customer segmentation: RFM features + k-means clustering, segment profiles
- [ ] Step 3 – Classification: predict repeat purchase of a segment with a decision tree, evaluation (cross-validation, confusion matrix)

---

## 👨‍💻 Author

Larry Nelson Azanguim Ndongmo
