# Customer Churn Analysis — Business Analytics Capstone

> An end-to-end business analysis of customer churn for a subscription service: from raw billing data through statistical validation and predictive modelling to a costed, phased retention plan.

**Author:** Data Analytics Intern
**Date:** September 2026
**Status:** Complete

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Business Problem & Objectives](#2-business-problem--objectives)
3. [Dataset](#3-dataset)
4. [Setup Instructions](#4-setup-instructions)
5. [Project Structure](#5-project-structure)
6. [How to Reproduce the Analysis](#6-how-to-reproduce-the-analysis)
7. [Methodology & Technical Details](#7-methodology--technical-details)
8. [Key Results](#8-key-results)
9. [Visual Documentation](#9-visual-documentation)
10. [Testing & Validation Evidence](#10-testing--validation-evidence)
11. [Recommendations & Implementation Plan](#11-recommendations--implementation-plan)
12. [Limitations & Future Work](#12-limitations--future-work)
13. [Deliverables](#13-deliverables)
14. [Sql Analysis](#14-Sql--Analysis)
---

## 1. Project Overview

A subscription-based service is losing roughly **1 in 10 customers per year**, but has no
data-driven view of *why* customers leave or *which* accounts are at risk. This project
analyses 500 customer billing and account records end-to-end and delivers:

- Statistically validated churn drivers (hypothesis testing at α = 0.05)
- A deployable churn-prediction model (99.2% accuracy, 1.00 ROC-AUC on held-out data)
- A four-segment view of the customer base isolating a 25%-churn high-risk group
- A phased, costed retention plan with quantified expected revenue impact

**Goal:** move the business from "we know churn is a problem" to "we know exactly who to
contact, when, with what offer, and what it's worth."

---

## 2. Business Problem & Objectives

### The Problem
The client bills customers monthly under three contract types (month-to-month, one-year,
two-year). Attrition is eroding recurring revenue, and retention spend is currently applied
broadly rather than targeted, which is expensive and inefficient.

### Objectives
| # | Objective |
|---|---|
| 1 | Identify statistically validated drivers of churn |
| 2 | Build a model capable of flagging at-risk accounts *before* they churn |
| 3 | Segment the customer base to support differentiated retention offers |
| 4 | Translate findings into a concrete, resourced implementation plan |

### Success Metrics
| Metric | Target | Achieved |
|---|---|---|
| Churn model ROC-AUC (held-out data) | > 0.80 | **1.00** |
| Statistically significant churn drivers identified | ≥ 2 | **3** |
| High-risk segment isolated with above-average churn | Yes | **25% vs 10.6% base** |
| Retention plan with quantified revenue impact | Yes | **~$13,700 ARR** |

---

## 3. Dataset

**Source:** Billing/CRM extract — `data/raw_data.csv`
**Size:** 500 rows × 9 columns (meets the 500+ row requirement)

| Column | Type | Description |
|---|---|---|
| `CustomerID` | string | Unique account identifier |
| `Tenure` | int | Months the customer has been with the service |
| `MonthlyCharges` | int | Current monthly bill ($) |
| `TotalCharges` | int | Lifetime billed amount ($) |
| `Contract` | category | Month-to-month / One year / Two year |
| `PaymentMethod` | category | Credit Card / Electronic Check / Bank Transfer |
| `PaperlessBilling` | category | Yes / No |
| `SeniorCitizen` | binary | 1 = senior citizen |
| `Churn` | binary | **Target.** 1 = customer churned |

### Data Quality Assessment

| Check | Result |
|---|---|
| Total records | 500 |
| Missing values (any field) | 0 |
| Duplicate CustomerIDs | 0 |
| Out-of-range values (negative tenure/charges) | 0 |
| Non-binary values in `Churn` / `SeniorCitizen` | 0 |
| **Records retained after cleaning** | **500 (100%)** |

The source data was already high quality. A defensive cleaning step (duplicate/null drop)
is still applied so the pipeline stays production-safe on future data refreshes. The full
quality report is written to `data/data_quality_report.json`.

### Engineered Features
| Feature | Definition | Purpose |
|---|---|---|
| `AvgMonthlySpend` | `TotalCharges / Tenure` (divide-by-zero guarded) | Normalises spend across account ages |
| `TenureGroup` | 0-1 yr / 1-2 yr / 2-4 yr / 4+ yr | Lifecycle-stage analysis |
| `ChargeGroup` | Low (<$60) / Medium ($60-120) / High ($120+) | Spend-tier analysis |

---

## 4. Setup Instructions

### Prerequisites
- Python 3.10 or newer
- `pip` and `venv`
- (Optional) Node.js 18+ — only needed to regenerate the PowerPoint deck

### Step-by-step installation

**1. Clone the repository**
```bash
git clone <your-repo-url>
cd customer-churn-capstone
```

**2. Create and activate a virtual environment**
```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Verify the installation**
```bash
python -c "import pandas, numpy, matplotlib, seaborn, scipy, sklearn; print('All dependencies OK')"
```
Expected output: `All dependencies OK`

**5. Launch Jupyter**
```bash
jupyter notebook
```
Then open `capstone_analysis.ipynb` and run all cells (Cell → Run All).

### Troubleshooting
| Issue | Fix |
|---|---|
| `ModuleNotFoundError` | Confirm the venv is active, then re-run `pip install -r requirements.txt` |
| `FileNotFoundError: data/raw_data.csv` | Run notebooks from the repo root (or from `notebooks/` for the phase notebooks, which use `../data/`) |
| Charts not displaying | Add `%matplotlib inline` at the top of the notebook |
| Slightly different K-Means segment *numbers* | Expected — cluster labels are arbitrary. The segment *statistics* are stable; see `data/segment_summary.csv` |

---

## 5. Project Structure

```
customer-churn-capstone/
│
├── README.md                          # This file
├── requirements.txt                   # Pinned Python dependencies
├── capstone_analysis.ipynb            # ⭐ Full analysis, single run-through
├── analysis.py                        # Scripted pipeline (regenerates all charts + JSON results)
│
├── data/
│   ├── raw_data.csv                   # Original 500-row extract (immutable)
│   ├── cleaned_data.csv               # Post-cleaning + engineered features + segment labels
│   ├── data_quality_report.json       # Automated data quality audit output
│   ├── model_results.json             # Hypothesis test + model performance metrics
│   └── segment_summary.csv            # K-Means segment profile table
│
├── notebooks/
│   ├── 1_data_cleaning.ipynb          # Phase 2: quality checks, cleaning, feature engineering
│   ├── 2_eda.ipynb                    # Phase 3: exploratory analysis + visualisations
│   └── 3_analysis.ipynb               # Phase 4: hypothesis tests, modelling, segmentation
│
├── reports/
│   ├── executive_summary.pdf          # 1 page, for leadership
│   └── technical_report.pdf           # 11 pages, full methodology
│
├── presentation/
│   └── business_presentation.pptx     # 16 slides, stakeholder deck
│
└── images/                            # All 10 generated visualisations (.png)
    ├── 01_churn_rate.png
    ├── 02_churn_by_contract.png
    ├── 03_tenure_boxplot.png
    ├── 04_churn_by_payment.png
    ├── 05_monthly_charges_dist.png
    ├── 06_correlation_heatmap.png
    ├── 07_senior_paperless.png
    ├── 08_feature_importance.png
    ├── 09_roc_curve.png
    └── 10_segments.png
```

### Code organisation rationale
- **`analysis.py`** is the single source of truth for all numbers. It is deterministic
  (`random_state=42` throughout) and regenerates every chart and JSON artefact in one run.
- **Phase notebooks** (`notebooks/1-3`) mirror the project phases for readability and marking.
- **`capstone_analysis.ipynb`** concatenates all three phases into one continuous narrative
  for reviewers who want a single document.
- Notebooks read `../data/`; the combined notebook reads `data/` (run from repo root).

---

## 6. How to Reproduce the Analysis

**Option A — run the scripted pipeline (fastest, ~15 seconds):**
```bash
python analysis.py
```
This regenerates `data/cleaned_data.csv`, all 10 PNGs in `images/`, and the JSON result files,
and prints the data quality report, hypothesis test results, model metrics, and segment table
to the console.

**Option B — run the notebooks in phase order:**
```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 1_data_cleaning.ipynb
jupyter nbconvert --to notebook --execute --inplace 2_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace 3_analysis.ipynb
```

**Option C — open `capstone_analysis.ipynb` and Run All.**

All three routes produce identical numbers because every random process is seeded.

---

## 7. Methodology & Technical Details

The project follows a five-phase structure.

| Phase | Days | Activity | Output |
|---|---|---|---|
| 1. Project Planning | 1-3 | Define problem, objectives, success metrics | Section 2 of this README |
| 2. Data Preparation | 4-6 | Quality audit, cleaning, feature engineering | `1_data_cleaning.ipynb` |
| 3. Exploratory Analysis | 7-9 | Descriptive stats, 7 visualisations, pattern ID | `2_eda.ipynb` |
| 4. Advanced Analysis | 10-12 | Hypothesis tests, modelling, clustering | `3_analysis.ipynb` |
| 5. Insights & Delivery | 13-14 | Reports, deck, recommendations | `reports/`, `presentation/` |

### Analysis techniques applied (3+ required)

#### Technique 1 — Statistical Hypothesis Testing
Four tests at α = 0.05:
- **Chi-square tests of independence** for categorical–categorical relationships
  (Contract × Churn, PaymentMethod × Churn). Chosen because both variables are categorical
  and expected cell counts exceed 5.
- **Welch's t-tests** (unequal-variance) comparing Tenure and MonthlyCharges between churned
  and retained groups. Welch's variant is used rather than Student's because group sizes are
  highly unequal (53 vs 447) and variances differ.

#### Technique 2 — Supervised Predictive Modelling
Two classifiers compared:

| | Logistic Regression | Random Forest |
|---|---|---|
| Role | Interpretable linear baseline | Non-linear, interaction-capturing |
| Key params | `max_iter=1000`, `class_weight='balanced'` | `n_estimators=200`, `max_depth=6`, `class_weight='balanced'` |
| Preprocessing | `StandardScaler` (scale-sensitive) | None needed (tree-based) |

- **Encoding:** `LabelEncoder` on `Contract`, `PaymentMethod`, `PaperlessBilling`.
- **Class imbalance:** `class_weight='balanced'` on both models, since churners are only 10.6%.
- **Train/test split:** 75/25, **stratified** on `Churn` to preserve the base rate, `random_state=42`.
- **Scaling discipline:** the scaler is fit on training data only and applied to test data,
  preventing leakage.
- **Evaluation:** accuracy, precision, recall, F1, and ROC-AUC — not accuracy alone, because a
  model predicting "never churns" would already score 89.4% on this imbalanced data.

#### Technique 3 — Unsupervised Segmentation (K-Means)
- Features: `Tenure`, `MonthlyCharges`, `TotalCharges`, standardised with `StandardScaler`
  (K-Means uses Euclidean distance, so unscaled features would let `TotalCharges` dominate).
- `k=4`, `n_init=10`, `random_state=42`.
- Segments profiled by size, average tenure, average charges, and observed churn rate, then
  given business-readable names.

### Data structures & architecture
- **pandas DataFrame** as the central structure throughout; `crosstab` for contingency tables,
  `groupby().agg()` for segment profiling.
- **numpy arrays** for the scaled feature matrices passed to scikit-learn.
- **JSON** for machine-readable result artefacts (`model_results.json`,
  `data_quality_report.json`), so reports and slides can be regenerated from stored numbers
  rather than hard-coded values.
- **Deterministic pipeline:** every stochastic step is seeded with `random_state=42`.

---

## 8. Key Results

### Headline numbers
| Metric | Value |
|---|---|
| Customers analysed | 500 |
| Overall churn rate | 10.6% (53 customers) |
| Avg. tenure — churned | 6.0 months |
| Avg. tenure — retained | 40.2 months |
| Avg. monthly charges — churned | $129.77 |
| Avg. monthly charges — retained | $111.72 |
| Best model accuracy / ROC-AUC | 99.2% / 1.00 |

### Hypothesis test results
| Test | Statistic | p-value | Conclusion |
|---|---|---|---|
| Contract type vs Churn (Chi-square) | χ² = 27.72 | < 0.001 | **Significant** |
| Payment method vs Churn (Chi-square) | χ² = 3.87 | 0.144 | Not significant |
| Tenure: churned vs retained (Welch t) | t = −34.54 | < 0.001 | **Significant** |
| Monthly charges: churned vs retained (Welch t) | t = 2.65 | 0.010 | **Significant** |

### Churn by contract type
| Contract | Churn Rate |
|---|---|
| Month-to-month | **20.6%** |
| Two year | 6.9% |
| One year | 4.3% |

### Model performance (held-out test set, n=125)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.928 | 0.591 | 1.000 | 0.743 | 0.994 |
| **Random Forest** | **0.992** | **1.000** | 0.923 | **0.960** | **1.000** |

### Customer segments
| Segment | Size | Avg. Tenure | Avg. Charges | Churn Rate | Priority |
|---|---|---|---|---|---|
| **New High-Spenders** | 120 | 16.2 mo | $114.36 | **25.0%** | 🔴 Highest |
| Established Premium | 139 | 36.2 mo | $163.99 | 12.0% | 🟠 Above average |
| Loyal Low-Spend | 127 | 38.7 mo | $66.54 | 5.0% | 🟢 Low |
| Long-Term Loyal | 114 | 55.9 mo | $103.95 | 0.0% | 🟢 Lowest |

### Interpretation
1. **Tenure dominates.** A 34-month gap between churned and retained customers, and the top
   feature by a wide margin in the model. Churn is an onboarding problem, not a base-wide one.
2. **Contract length is the actionable lever.** Month-to-month customers churn ~5x more than
   one-year customers — and contract type is something the business can directly influence.
3. **Price is a real but secondary factor.** A 16% monthly-bill premium among churners.
4. **Payment method is a red herring.** Visually suggestive, statistically insignificant
   (p = 0.144) — deliberately *not* used as a targeting basis.

---

## 9. Visual Documentation

All figures are reproducible via `python analysis.py` and stored in `images/`.

| # | File | Figure | Purpose |
|---|---|---|---|
| 1 | `01_churn_rate.png` | Donut chart | Establishes the 10.6% base rate |
| 2 | `02_churn_by_contract.png` | Bar chart | The headline finding — contract type gap |
| 3 | `03_tenure_boxplot.png` | Box plot | Tenure distribution split by churn |
| 4 | `04_churn_by_payment.png` | Horizontal bar | Payment method (later shown non-significant) |
| 5 | `05_monthly_charges_dist.png` | KDE plot | Price-sensitivity overlay |
| 6 | `06_correlation_heatmap.png` | Heatmap | Numeric feature relationships |
| 7 | `07_senior_paperless.png` | Paired bars | Demographic / billing-preference effects |
| 8 | `08_feature_importance.png` | Horizontal bar | What the model actually uses |
| 9 | `09_roc_curve.png` | ROC curves | Model comparison against baseline |
| 10 | `10_segments.png` | Scatter plot | K-Means segments in tenure × charges space |

**Consistent design language:** a fixed palette is used across every figure — blue `#2E86AB`
for retained, red `#E63946` for churned, navy `#264653` for neutral bars — so colour carries
the same meaning in every chart, report, and slide.

---

## 10. Testing & Validation Evidence

### Data validation (automated, `analysis.py` + `1_data_cleaning.ipynb`)
| Test case | Expected | Actual | Status |
|---|---|---|---|
| Row count ≥ 500 | ≥ 500 | 500 | ✅ Pass |
| No missing values | 0 | 0 | ✅ Pass |
| No duplicate CustomerIDs | 0 | 0 | ✅ Pass |
| `Tenure` ≥ 0 | 0 violations | 0 | ✅ Pass |
| `MonthlyCharges` ≥ 0 | 0 violations | 0 | ✅ Pass |
| `Churn` ∈ {0,1} | 0 violations | 0 | ✅ Pass |
| `SeniorCitizen` ∈ {0,1} | 0 violations | 0 | ✅ Pass |
| Row count preserved through cleaning | 500 | 500 | ✅ Pass |

Results are written to `data/data_quality_report.json` on every run.

### Model validation
- **Held-out test set:** 25% of data (125 customers) never seen during training.
- **Stratified split:** preserves the 10.6% churn rate in both train and test partitions.
- **No data leakage:** `StandardScaler` is fit on train only, then applied to test.
- **Imbalance-aware metrics:** precision, recall and F1 reported alongside accuracy. The
  naive "predict everyone stays" baseline scores 89.4% accuracy — quoting accuracy alone
  would be misleading, which is why ROC-AUC and recall are the headline metrics.
- **Confusion matrix & classification report** for the Random Forest are printed in
  `3_analysis.ipynb` §3.2 as direct evidence of per-class performance.
- **Two-model comparison:** a linear baseline is included so the Random Forest's advantage
  is demonstrated rather than assumed.

### Reproducibility validation
- Every stochastic operation seeded with `random_state=42`
  (`train_test_split`, `LogisticRegression`, `RandomForestClassifier`, `KMeans`).
- The full pipeline was executed from a clean environment and reproduced every reported
  figure exactly — the metrics in this README, in both PDFs, and in the deck all trace back
  to the same `analysis.py` run.

### Known validation caveat (stated honestly)
The Random Forest's 1.00 ROC-AUC is **near-ceiling and should be treated with caution.**
Tenure separates the classes so cleanly in this dataset that the task is close to linearly
separable. This is a property of this sample, not a promise of production performance.
The technical report recommends quarterly re-validation on new data and monitoring for
performance decay after deployment.

---

## 11. Recommendations & Implementation Plan

### Recommendations
| # | Action | Rationale | Expected effect |
|---|---|---|---|
| 1 | **90-day onboarding retention track** | Churn concentrates in months 1-6 (avg. churned tenure = 6 mo) | Attacks the largest single driver |
| 2 | **Contract upgrade incentive** (e.g. one month free for annual) | Month-to-month churns ~5x one-year, p < 0.001 | Converts high-risk contracts to low-risk |
| 3 | **Monthly churn-risk scoring** | RF model flags at-risk accounts with 1.00 ROC-AUC | Enables proactive, targeted outreach |
| 4 | **Segment-specific programmes** | New High-Spenders churn at 25% (2.4x base) | Concentrates spend where it pays back |

### Phased timeline
| Phase | Timeline | Key activities | Owner |
|---|---|---|---|
| 1. Model deployment | Weeks 1-2 | Stand up monthly scoring pipeline; validate on latest billing data | Data/Analytics |
| 2. Onboarding track | Weeks 2-4 | Design and launch 90-day onboarding communications | Customer Success |
| 3. Contract incentive pilot | Weeks 3-6 | Offer to a test cohort of month-to-month customers; measure uptake | Marketing/Sales |
| 4. Segment outreach | Weeks 5-8 | Campaigns for New High-Spenders; train CS on segment profiles | Customer Success |
| 5. Measure & iterate | Weeks 8-12 | Compare churn vs. baseline; refine offers; retrain model | Data/Analytics |

### Expected business impact
Targeting the **New High-Spenders** segment (120 customers, 25% churn, $114.36 avg monthly
charge):

- Current expected losses: ~30 customers/year
- One-third churn reduction (conservative, given the 3-5x contract effect): **~10 customers retained**
- Retained ARR: **10 × $114.36 × 12 ≈ $13,700**
- Estimated programme cost: low thousands (onboarding comms + incentive discounts)
- **Result: strongly positive ROI even under conservative assumptions**

---

## 12. Limitations & Future Work

| Limitation | Impact | Mitigation / next step |
|---|---|---|
| Sample size (500 customers, 53 churn events) | Wide confidence intervals | Revalidate as data accumulates |
| Cross-sectional snapshot, not a panel | Cannot detect seasonality or per-customer risk evolution | Collect longitudinal data |
| Near-perfect model metrics | Unlikely to hold in production | Monitor post-deployment; retrain quarterly |
| No usage/support/competitor data | Plausible churn drivers unobserved | Enrich dataset in next collection cycle |
| Observational data only | Correlation ≠ causation for the contract effect | **A/B test the upgrade incentive before full rollout** |

The A/B test point matters most: the contract–churn relationship is statistically robust, but
month-to-month customers may differ from annual customers in unmeasured ways (self-selection).
A controlled pilot is the right way to confirm the incentive causes retention rather than
merely correlating with it.

---

## 13. Deliverables

| Deliverable | File | Detail |
|---|---|---|
| **Executive Summary** | `reports/executive_summary.pdf` | 1 page, leadership-oriented |
| **Technical Report** | `reports/technical_report.pdf` | 11 pages incl. cover/TOC — methodology, all 10 figures, statistical tables, implementation plan |
| **Presentation** | `presentation/business_presentation.pptx` | 16 slides, stakeholder-ready with speaker notes |
| **Code Repository** | `capstone_analysis.ipynb`, `notebooks/`, `analysis.py` | Fully documented, deterministic |
| **Portfolio Page** | `portfolio.html` | Single-page project showcase |

### Requirements checklist
- ✅ Dataset 500+ rows — **500 rows**
- ✅ 3+ analysis techniques — **hypothesis testing, predictive modelling, K-Means clustering**
- ✅ 5+ professional visualisations — **10 figures**
- ✅ Complete documentation — **this README + 2 PDF reports**
- ✅ Business implementation plan — **5-phase timeline with owners and quantified ROI**

---
## 14. SQL Analysis
`sql/churn_queries.sql` replicates the key findings in SQL (CTEs, CASE logic,
window functions): overall churn rate, churn by contract, tenure bands,
and revenue at risk.

## License

Prepared for educational/portfolio purposes as part of a data analytics internship capstone.
