# Credit Default Predictor

A complete end-to-end machine learning pipeline for predicting credit card default, built with banking risk management best practices.

## Project Overview

**Problem:** Predict whether a credit card client will default on their next payment, using historical behavioral and demographic data.

**Dataset:** [UCI Credit Card Default Dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) — 30,000 clients, 24 features, binary target (~22% default rate).

**Key Results:**
- **Model Champion:** XGBoost with AUC-ROC of 78.11% (validated with 5-fold stratified CV: 78.32% ± 0.0078)
- **Feature Engineering Impact:** 8 of the top 10 most important features were custom-engineered, not original dataset variables
- **Explainability:** Full SHAP analysis for individual prediction explanations (regulatory compliance ready)

## Project Structure

```
credit-default-predictor/
│
├── data/
│   ├── UCI_Credit_Card.csv              # Original dataset
│   └── credit_data_engineered.csv       # Dataset with engineered features
│
├── notebooks/
│   ├── 01_exploracion_inicial.ipynb     # EDA and data quality analysis
│   ├── 02_analisis_estadistico.ipynb    # Statistical tests + SQL with DuckDB
│   ├── 03_feature_engineering.ipynb     # 16 business-driven features
│   ├── 04_modelado.ipynb               # Model comparison and champion selection
│   └── 05_evaluacion_e_interpretacion.ipynb  # SHAP + threshold optimization + PSI
│
├── outputs/                             # Exported visualizations
│   ├── 01_distribucion_target.png
│   ├── 02_boxplots_outliers.png
│   ├── 03_tasa_default_categoricas.png
│   ├── 05_matriz_confusion_lr.png
│   ├── 06_feature_importance_rf.png
│   ├── 07_feature_importance_xgb.png
│   ├── 08_curvas_roc_comparacion.png
│   ├── 09_shap_summary.png
│   ├── 10_shap_waterfall_alto_riesgo.png
│   ├── 11_shap_waterfall_bajo_riesgo.png
│   └── 12_umbral_optimizacion.png
│
├── README.md
└── requirements.txt
```

## Methodology

This project follows an adapted **CRISP-DM** methodology with banking-specific considerations:

### Notebook 1 — Exploratory Data Analysis

- Data quality checks: 35 duplicates detected and removed, undocumented values in `EDUCATION` and `MARRIAGE` consolidated
- Target analysis: 22% default rate — moderate imbalance requiring stratified splits and appropriate metrics
- Outlier analysis with Tukey's method — monetary variables show right-skewed distributions typical of retail banking
- Business interpretation: outliers in `LIMIT_BAL` represent premium segment clients (legitimate, not errors)

### Notebook 2 — Statistical Analysis + SQL

- **SQL with DuckDB:** window functions (RANK, ROW_NUMBER), GROUP BY with HAVING, CASE WHEN for pivoting — practiced directly on CSV files
- **Statistical tests applied:**
  - t-test for AGE: statistically significant (p=0.018) but practically irrelevant (delta = 0.30 years). Key learning: with ~30K samples, even trivial differences reach significance
  - Chi-squared for EDUCATION: strong association (chi² = 160.46, p < 0.001). Anomalous finding: "Others" category with 7.1% default rate vs 22% average
  - Mann-Whitney U for LIMIT_BAL: massive difference — median $90K (defaulters) vs $150K (non-defaulters), p < 0.001

### Notebook 3 — Feature Engineering

Created **16 business-driven features** across 4 categories:

| Category | Features | Best Performer |
|---|---|---|
| **Financial ratios** | Credit utilization, payment/billing ratio, current debt vs limit | `uso_limite_pct` (+90.6% lift) |
| **Temporal aggregations** | Billing volatility, payment trend, worst delinquency, months with delinquency | `peor_mora` (top feature in all 3 models) |
| **Binary flags** | High utilization flag, any delinquency flag, critical delinquency flag, low payment flag | `flag_mora_critica` (2.09x lift) |
| **Log transformations** | Log-transformed monetary variables for linearity | `LIMIT_BAL_log` |

**Key finding:** `flag_tendencia_negativa` was designed but discarded after validation showed lift = 0.97x (no predictive value). Documented as a professional learning: quantitative validation must precede assumption.

**Winsorization** applied at 99th percentile to control extreme values while preserving discriminative power.

### Notebook 4 — Modeling

Three models compared with appropriate methodology:

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 74.07% | 44.06% | 63.75% | 52.11% | 77.04% |
| Random Forest | 77.54% | 49.37% | 59.02% | 53.77% | 78.01% |
| **XGBoost (champion)** | 75.51% | 46.07% | 62.75% | 53.13% | **78.11%** |

**5-Fold Stratified Cross-Validation:**

| Model | AUC Mean | AUC Std |
|---|---|---|
| Logistic Regression | 77.49% | 0.0081 |
| Random Forest | 78.27% | 0.0088 |
| **XGBoost** | **78.32%** | **0.0078** |

**Champion selection rationale:** XGBoost selected for best AUC (78.32%), highest stability (lowest std = 0.0078), and robust feature importance without multicollinearity artifacts observed in logistic regression.

**Multicollinearity detected** in logistic regression: correlated delinquency features produced contradictory coefficients. XGBoost and Random Forest proved robust to this issue.

### Notebook 5 — Evaluation and Explainability

- **SHAP global analysis:** confirmed `peor_mora` as dominant driver (43.5% importance in XGBoost). 6/10 top features consistent between SHAP and model-native importance
- **SHAP local analysis:** waterfall plots for individual predictions — high-risk client (97% predicted default) and low-risk client (2.5%). Each prediction fully decomposable into feature contributions
- **Threshold optimization:** analyzed precision-recall trade-off across thresholds. Default 0.5 threshold is a starting point; optimal threshold depends on business cost of false negatives vs false positives
- **PSI monitoring:** implemented Population Stability Index for data drift detection with banking-standard thresholds (< 0.10 stable, 0.10-0.25 investigate, > 0.25 retrain)

## Key Insights

1. **Feature engineering dominated model performance:** 8 of 10 top features were custom-engineered, validating that domain knowledge adds substantial predictive value over raw variables

2. **Counterintuitive patterns identified:** high billing volatility REDUCES default risk — active, healthy credit users vary their spending; defaulters show flat patterns because they are maxed out

3. **Statistical vs practical significance:** with 30K observations, even a 0.30-year age difference reached statistical significance (p=0.018) but has zero practical relevance for banking decisions

4. **Simple models compete when features are strong:** logistic regression (AUC 77%) came within 1 point of XGBoost (AUC 78%) — evidence that solid feature engineering reduces the marginal value of model complexity

## Tech Stack

- **Python 3.13** — core language
- **pandas, numpy** — data manipulation
- **DuckDB** — SQL queries directly on CSV files
- **scikit-learn** — preprocessing, logistic regression, random forest, metrics
- **XGBoost** — gradient boosting classifier
- **SHAP** — model explainability
- **matplotlib, seaborn** — visualization
- **scipy** — statistical tests

## About

**Author:** Saray Garcia — Senior Analyst, Data & AI Risk @ Scotia GBS Colombia

**Background:** Statistics + Economics (Cum Laude) | Previously: Risk Model Design @ Davivienda (credit scoring, AML graph analytics with NetworkX, production model monitoring with PSI/YAML configurations)

**Contact:** [LinkedIn](https://linkedin.com/in/saraydgarciag) | [GitHub](https://github.com/saraygarcia)
