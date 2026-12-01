# FairLend Kenya

**An AI ethics case study on bias and fairness in Kenyan digital lending, using real FinAccess 2024 survey data.**

Course project for DSA 2020 — Introduction to Artificial Intelligence (USIU-Africa).

> **Educational use only.** The model predicts whether a person *uses* digital credit, which reflects both demand and lender decisions. It is **not** a record of loan approvals and does not describe any named lender. Never use it to make real lending decisions.

---

## What this project does

1. **Audits real data.** Uses the FinAccess 2024 household survey (19,750 adults after removing 1,121 respondents aged 16-17) to compare digital credit use by gender, age group and county.
2. **Trains two simple models.** Logistic regression predicting digital credit usage, one *with* gender and one *without*.
3. **Tests group fairness.** Selection rates, disparate impact and error-rate gaps, not just accuracy.
4. **Checks repayment evidence.** Tests whether reported defaults could justify the gaps.
5. **Runs a local web demo.** Enter an applicant profile and compare each model's decision.

## Key findings

| Finding | Result |
|---|---|
| Gender gap in digital credit use | Women 37.0% vs men 43.1% (6.1 pp, 95% CI 4.0 to 8.2) |
| Adjusted odds ratio for women (age and county held fixed) | 0.72 (95% CI 0.68 to 0.77) |
| County gap | 43.6 pp, from Garissa (12.6%) to Nandi (56.2%) |
| Reported default among users | Women 67.6%, men 67.6%, so no repayment-based justification for the gap |
| Model with gender: disparate impact (women / men) | 0.74, below the 0.8 rule of thumb |
| Model without gender: disparate impact | 1.01, with almost no loss in accuracy (AUC 0.692 vs 0.696) |

**Caution:** the model without gender only looks fair because its remaining features (age, county) are weak gender proxies in this data. Richer features such as phone type or mobile-money history could reintroduce bias, so the audit must be repeated whenever features change.

Full details, tables, ethical issues and mitigation strategies are in [`PROJECT_REPORT.md`](PROJECT_REPORT.md).

## Project structure

```
fairlend/
├── train.py              # analysis, models, fairness metrics, figures
├── server.py             # local server and API (standard library only)
├── index.html            # website front end
├── artifacts.json        # saved results used by the server
├── PROJECT_REPORT.md     # full written report
├── data/
│   └── FinAccess2024_reduced.csv
└── figures/              # charts used in the report
```

## How to run

1. Install Python 3.8+.
2. Install dependencies (only needed for step 3):
   ```bash
   pip install pandas numpy scikit-learn matplotlib
   ```
3. *(Optional)* Re-run the analysis. `artifacts.json` and `figures/` are already included, so you can skip this unless you change the data or model:
   ```bash
   python train.py
   ```
4. Start the server (standard library only):
   ```bash
   python server.py
   ```
5. Open http://localhost:8000

## Method summary

- **Target:** `digital_credit_usage` (1 = uses digital credit).
- **Features:** age group, county, and (Model A only) gender.
- **Split:** 75/25 stratified train/test, seed 42. Fairness metrics are computed on the 4,938 held-out rows.
- **Threshold:** 0.4 (overall usage is about 39.9%, so 0.5 would select very few people).
- **Weights:** descriptive percentages are survey-weighted; models are trained unweighted because the weights are highly skewed.

## Limitations

- The target is usage, not approval, so it is a proxy for access.
- The data are cross-sectional and self-reported, with only gender, age and county (no income or repayment history).
- The model is a teaching classifier, not a production credit-risk system.
- Selection parity alone is not a complete fairness assessment, and the 0.4 threshold is a choice.

## Data source

FinAccess Household Survey 2024 (FSD Kenya, Central Bank of Kenya, KNBS). Please check the FSD Kenya terms of use before redistributing the data.

## Author

Toby ([@tobbi3176](https://github.com/tobbi3176)), Data Science and Analytics, USIU-Africa.
