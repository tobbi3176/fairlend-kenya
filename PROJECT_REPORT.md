# Project 9: AI Ethics Case Study on Kenyan Applications
## Topic: Bias and Fairness in Digital Lending (real-data version)

**Course:** DSA 2020 — Introduction to Artificial Intelligence

### 1. Introduction
Digital credit delivered through mobile platforms can widen access to loans, but automated credit screening raises concerns about unequal outcomes, privacy and transparency. This case study audits real Kenyan survey data for gender and location gaps in digital credit use, then trains simple classifiers to show how such patterns can be learned and reproduced by an automated lending tool.

This project does not claim that any particular lender uses the model here or discriminates. The model is a teaching tool trained on survey responses, not on lender decision records.

### 2. Objectives
- Explain algorithmic bias in Kenyan digital credit.
- Measure gender, age and county gaps in digital credit use from real survey data.
- Train a logistic regression classifier and compare a model that includes gender with one that excludes it.
- Evaluate group fairness (selection rates, disparate impact, error-rate gaps), not just accuracy.
- Test whether repayment evidence can justify the gaps.
- Recommend fairness, privacy, transparency and accountability safeguards.

### 3. Research context
Oluoch and Alhassan (2025/2026) analyse Kenyan FinAccess survey waves and report that women are less likely to apply for digital loans and that women who apply face lower approval rates. Johnen, Parlasca and Mußhoff (2021) find that digital credit in Kenya expands borrowing opportunities but is also associated with a large share of credit blacklisting. The ODPC guidance for digital credit providers addresses profiling, automated processing, human intervention and the ability to contest automated decisions. CEGA's project on manipulation-proof credit scoring describes smartphone-data-based scoring and its transparency challenges.

### 4. Data and method
**Data.** FinAccess 2024 household survey extract (`data/FinAccess2024_reduced.csv`): 20,871 respondents with gender, age group, county, an individual survey weight, usage indicators for several credit products, a self-reported default indicator and the main barrier to credit.

**Preparation.** 1,121 respondents aged 16–17 were removed because minors cannot contract loans, leaving 19,750 adults. The target is `digital_credit_usage` (1 = uses digital credit). All descriptive percentages are survey-weighted; models are trained unweighted because the weights are highly skewed (20 to 73,500).

**Important limitation of the target.** Digital credit *use* reflects both whether people want a loan and whether lenders served them. It is a proxy for access, not a record of approvals.

**Models.** Logistic regression (scikit-learn) on a 75/25 stratified train/test split (seed 42). Model A uses age group, county and gender. Model B uses age group and county only. Decisions use a threshold of 0.4 (the overall usage rate is about 39.9%, so 0.5 would select very few people). Fairness metrics are computed on the 4,938 held-out rows. An adjusted odds ratio for gender (age and county held fixed) is estimated with unpenalised logistic regression and a Wald confidence interval.

### 5. Results
**5.1 Gender gap.** 37.0% of women and 43.1% of men use digital credit, a gap of 6.1 percentage points (bootstrap 95% CI 4.0 to 8.2). The gap appears in every age group and is largest among people over 55 (Figure 1).

| Age group | Women | Men | Gap (pp) |
|---|---|---|---|
| 18-25 | 28.8% | 35.3% | 6.5 |
| 26-35 | 49.5% | 55.6% | 6.1 |
| 36-45 | 46.7% | 50.2% | 3.5 |
| 46-55 | 39.9% | 42.2% | 2.2 |
| Above 55 | 14.5% | 23.2% | 8.7 |

![Figure 1](figures/fig1_age_gender.png)

After controlling for age and county, women's odds of using digital credit are **0.72×** men's (95% CI 0.68–0.77; survey-weighted estimate 0.77). Age and location do not explain the gap.

**5.2 Other credit products (weighted use, %).**

| Product | Women | Men | Gap (pp) |
|---|---|---|---|
| Any loan | 62.6% | 65.5% | 2.9 |
| Formal loan | 42.3% | 50.5% | 8.2 |
| Digital credit | 37.0% | 43.1% | 6.1 |
| Fuliza | 16.8% | 20.1% | 3.3 |
| Hustler Fund | 26.1% | 31.8% | 5.7 |

**5.3 Location gap.** County usage differs by 43.6 percentage points between the lowest and highest counties. Lowest: Garissa (12.6%), Marsabit (13.6%), Tana River (14.4%). Highest: Nandi (56.2%), Uasin Gishu (55.7%), Kiambu (55.1%) (Figure 2). The location gap is much larger than the gender gap, which points to a digital and infrastructure divide.

![Figure 2](figures/fig2_county.png)

**5.4 Repayment evidence.** Among digital-credit users, 67.6% of women and 67.6% of men report a default on loans or debt. Women are not riskier on this measure, so it gives no repayment-based justification for treating them differently. The default indicator is self-reported and covers loans or debt generally, and the level is high, so it should be read as a comparison between groups, not as a default rate.

**5.5 Stated barriers.** Among non-users who named a barrier, the top reasons are: women — Affordability 32.6%, Trust 25.3%, Relevance/Suitability 21.5%; men — Affordability 29.5%, Trust 25.5%, Relevance/Suitability 23.2%.

**5.6 Model fairness (test set, threshold 0.4).**

| Metric | Model A (with gender) | Model B (without gender) |
|---|---|---|
| AUC | 0.696 | 0.692 |
| Accuracy | 63.9% | 64.4% |
| Selected: women | 39.7% | 46.4% |
| Selected: men | 53.6% | 45.8% |
| Disparate impact (W/M) | 0.74 | 1.01 |
| True-positive-rate gap (M−W, pp) | 11.4 | -4.8 |
| False-positive-rate gap (M−W, pp) | 12.3 | -1.5 |

![Figure 3](figures/fig3_fairness.png)

### 6. Interpretation
Model A learns the historical gender gap and turns it into a rule: with gender included, women are selected far less often (disparate impact 0.74, below the 0.8 rule of thumb). Removing gender (Model B) brings selection rates to parity and costs almost nothing in accuracy.

Two cautions apply. First, Model B only looks fair because the only remaining features are age and county, which are not strong gender proxies in this data. A real credit model would add features such as phone type, mobile-money history or income, which often do act as proxies, so the audit must be repeated whenever features change. Second, parity in selection does not repair the underlying label: the training labels record who *was* served, and the 6.1 pp gap is not explained by age, county or reported repayment. Fairness should be assessed on group outcomes and error rates, and labels should be built from repayment outcomes rather than past access.

### 7. Ethical issues
- **Gender bias:** past inequality becomes a training signal.
- **Location bias:** counties with the lowest use are those with thinner infrastructure and records; excluding them deepens the digital divide.
- **Transparency:** applicants should receive main reasons and a way to challenge decisions.
- **Privacy:** collect only necessary, proportionate data with meaningful consent.
- **Accountability:** lenders remain responsible for automated outcomes and must offer human review.
- **Financial inclusion:** a model should not exclude people for having limited digital footprints.

### 8. Proposed mitigation strategies
1. Audit selection and error rates by gender, age and county before and after deployment.
2. Do not use gender as a feature; review remaining features for proxy effects.
3. Train on repayment outcomes rather than past usage.
4. Use affordability evidence and alternative verification for thin-file applicants.
5. Give clear reasons, correction mechanisms, human review and an appeal route (ODPC guidance).
6. Apply data minimisation, consent and secure retention.
7. Re-test regularly and involve compliance, consumer-protection and affected-community perspectives.

### 9. Limitations
The target is usage, not approval. The data are cross-sectional and self-reported, and the extract has only gender, age and county (no income or repayment history). The model is a teaching classifier, not a production credit-risk system. Survey weights are used for descriptive rates but not for model training. Selection parity alone is not a complete fairness assessment. The threshold of 0.4 is a choice; Figure 3 shows results across thresholds.

### 10. Conclusion
Real survey data show a persistent gender gap in digital credit use (6.1 pp; adjusted odds ratio 0.72) and a far larger county gap, with no difference in reported repayment between women and men. A model trained on these outcomes reproduces the gender gap unless gender is excluded and the results are audited. Real-world conclusions about any lender require lender decision data and independent audits.

### 11. References
1. Oluoch, W. & Alhassan, A. (2025/2026). *Bridging the gender credit gap in low-income countries: The impact of digital financial inclusion.* Emerging Markets Review, 70, 101389. https://doi.org/10.1016/j.ememar.2025.101389
2. Johnen, C., Parlasca, M. & Mußhoff, O. (2021). *Promises and pitfalls of digital credit: Empirical evidence from Kenya.* PLOS ONE, 16(7), e0255215. https://doi.org/10.1371/journal.pone.0255215
3. Office of the Data Protection Commissioner, Kenya. *Guidance Note for Digital Credit Providers.* https://www.odpc.go.ke/wp-content/uploads/2024/02/ODPC-Guidance-Note-for-Digital-Credit-Providers.pdf
4. CEGA. *Manipulation-Proof Credit Scoring Algorithms in Kenya.* https://cega.berkeley.edu/collection/building-better-credit-scoring-algorithms/
5. FinAccess Household Survey 2024 (FSD Kenya, Central Bank of Kenya, KNBS). Data source for `FinAccess2024_reduced.csv`. *Add the exact citation/URL from where you downloaded it.*
