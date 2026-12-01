"""
FairLend Kenya (real-data version) - analysis + model training.

Reads data/FinAccess2024_reduced.csv (FinAccess 2024 survey extract), audits
digital-credit USAGE by gender / age / county, trains two logistic-regression
models (with and without gender), evaluates group fairness, and writes
artifacts.json (used by server.py) and figures/*.png (used in the report).

Run:  python train.py        (needs pandas, numpy, scikit-learn, matplotlib)
Then: python server.py       (standard library only)
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split

SEED = 42
THRESHOLD = 0.40          # decision threshold used for the audit and the web demo
CSV = "data/FinAccess2024_reduced.csv"

# ------------------------------------------------------------------ load + clean
raw = pd.read_csv(CSV)
n_raw = len(raw)
df = raw.rename(columns={"gender_selected_individual": "gender",
                         "individual_survey_weight": "w"}).copy()
df["gender"] = df["gender"].replace({"Female": "Woman", "Male": "Man"})
n_minors = int((df["age_group"] == "16-17").sum())
df = df[df["age_group"] != "16-17"].reset_index(drop=True)   # cannot contract loans
df["y"] = (df["digital_credit_usage"] == "Usage").astype(int)        # model label
df["default"] = (df["reported_default_on_loans_or_debt"] == "Yes").astype(int)

AGE_ORDER = ["18-25", "26-35", "36-45", "46-55", "Above 55"]
COUNTIES = sorted(df["county"].unique())

def wrate(d, col="y"):
    return float(np.average(d[col], weights=d["w"]) * 100)

# ------------------------------------------------------------------ descriptive audit
overall = wrate(df)
by_gender = {g: wrate(d) for g, d in df.groupby("gender")}
gap_pp = by_gender["Man"] - by_gender["Woman"]

# bootstrap CI for the weighted gender gap
rng = np.random.default_rng(SEED)
y, w, isw = df["y"].values, df["w"].values, (df["gender"] == "Woman").values
gaps = []
for _ in range(1000):
    i = rng.integers(0, len(df), len(df))
    yy, ww, ff = y[i], w[i], isw[i]
    gaps.append(np.average(yy[~ff], weights=ww[~ff]) * 100 - np.average(yy[ff], weights=ww[ff]) * 100)
gap_ci = [float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))]

by_age_gender = {a: {g: wrate(df[(df.age_group == a) & (df.gender == g)]) for g in ["Woman", "Man"]}
                 for a in AGE_ORDER}
by_county = sorted(({"county": c, "rate": wrate(d), "n": int(len(d))} for c, d in df.groupby("county")),
                   key=lambda r: r["rate"])
county_spread = by_county[-1]["rate"] - by_county[0]["rate"]

# other credit products (gender gaps)
products = {}
for col, label in [("loan_usage_overall", "Any loan"), ("formal_loan_usage", "Formal loan"),
                   ("digital_credit_usage", "Digital credit"), ("fuliza_loan_usage", "Fuliza"),
                   ("hustler_fund_loan_usage", "Hustler Fund")]:
    t = df.assign(v=(df[col] == "Usage").astype(int))
    products[label] = {g: wrate(d, "v") for g, d in t.groupby("gender")}

# repayment evidence: among digital-credit users, who reports default?
users = df[df.y == 1]
default_users = {g: wrate(d, "default") for g, d in users.groupby("gender")}

# stated barriers among non-users (0 = no barrier recorded)
nonu = df[(df.loan_usage_overall == "Non-usage") & (df.main_barrier_to_credit != "0")]
barriers = {}
for g, d in nonu.groupby("gender"):
    s = d.groupby("main_barrier_to_credit")["w"].sum()
    barriers[g] = (s / s.sum() * 100).round(1).sort_values(ascending=False).to_dict()

# ------------------------------------------------------------------ design matrices
def design(frame, use_gender):
    cols = {}
    for a in AGE_ORDER[1:]:
        cols[f"age:{a}"] = (frame.age_group == a).astype(float)
    for c in COUNTIES[1:]:
        cols[f"county:{c}"] = (frame.county == c).astype(float)
    if use_gender:
        cols["gender:Woman"] = (frame.gender == "Woman").astype(float)
    return pd.DataFrame(cols)

X_a, X_b = design(df, True), design(df, False)

# adjusted odds ratio for women (age + county held fixed), Wald CI from the Hessian
Xc = np.column_stack([np.ones(len(df)), X_a.values])
lr = LogisticRegression(C=1e6, max_iter=5000).fit(X_a, df.y)
beta = np.r_[lr.intercept_, lr.coef_[0]]
p = 1 / (1 + np.exp(-Xc @ beta))
cov = np.linalg.inv((Xc * (p * (1 - p))[:, None]).T @ Xc)
j = list(X_a.columns).index("gender:Woman") + 1
or_est = float(np.exp(beta[j]))
or_ci = [float(np.exp(beta[j] - 1.96 * np.sqrt(cov[j, j]))), float(np.exp(beta[j] + 1.96 * np.sqrt(cov[j, j])))]
lr_w = LogisticRegression(C=1e6, max_iter=5000).fit(X_a, df.y, sample_weight=df.w / df.w.mean())
or_weighted = float(np.exp(lr_w.coef_[0][list(X_a.columns).index("gender:Woman")]))

# ------------------------------------------------------------------ train / test
idx_tr, idx_te = train_test_split(df.index, test_size=0.25, random_state=SEED, stratify=df.y)
test = df.loc[idx_te].copy()

def fairness(frame, score, thr):
    s = (score >= thr).astype(int)
    out = {}
    for g in ["Woman", "Man"]:
        m = (frame.gender == g).values
        out[g] = dict(selection=float(s[m].mean()),
                      tpr=float(s[m & (frame.y.values == 1)].mean()),
                      fpr=float(s[m & (frame.y.values == 0)].mean()))
    out["disparate_impact"] = (out["Woman"]["selection"] / out["Man"]["selection"]) if out["Man"]["selection"] > 0 else float("nan")
    out["tpr_gap_pp"] = (out["Man"]["tpr"] - out["Woman"]["tpr"]) * 100
    out["fpr_gap_pp"] = (out["Man"]["fpr"] - out["Woman"]["fpr"]) * 100
    return out

models, sweep = {}, {}
for key, X in [("with_gender", X_a), ("without_gender", X_b)]:
    m = LogisticRegression(C=1.0, max_iter=5000).fit(X.loc[idx_tr], df.y[idx_tr])
    score = m.predict_proba(X.loc[idx_te])[:, 1]
    models[key] = dict(
        intercept=float(m.intercept_[0]),
        coef=dict(zip(X.columns, map(float, m.coef_[0]))),
        auc=float(roc_auc_score(test.y, score)),
        accuracy=float(accuracy_score(test.y, score >= THRESHOLD)),
        fairness=fairness(test, score, THRESHOLD))
    sweep[key] = [{"thr": float(t), **{k: v for k, v in fairness(test, score, t).items()
                                       if k in ("disparate_impact", "tpr_gap_pp")}}
                  for t in np.arange(0.2, 0.61, 0.05)]

# ------------------------------------------------------------------ figures
GREEN, LIGHT, GREY = "#176b4b", "#8fc4a8", "#9aa7a0"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

fig, ax = plt.subplots(figsize=(7, 3.6))
x = np.arange(len(AGE_ORDER)); wd = 0.38
ax.bar(x - wd/2, [by_age_gender[a]["Woman"] for a in AGE_ORDER], wd, label="Women", color=GREEN)
ax.bar(x + wd/2, [by_age_gender[a]["Man"] for a in AGE_ORDER], wd, label="Men", color=LIGHT)
ax.set_xticks(x, AGE_ORDER); ax.set_ylabel("Digital credit usage (%, weighted)")
ax.set_title("Digital credit usage by age group and gender"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("figures/fig1_age_gender.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 8.5))
names = [r["county"] for r in by_county]; vals = [r["rate"] for r in by_county]
ax.barh(names, vals, color=[GREEN if v >= overall else GREY for v in vals])
ax.axvline(overall, color="#333", lw=0.8, ls="--"); ax.set_xlabel("Digital credit usage (%, weighted)")
ax.set_title("Digital credit usage by county (dashed = national)"); ax.tick_params(axis="y", labelsize=7)
fig.tight_layout(); fig.savefig("figures/fig2_county.png", dpi=160); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
for key, lab, col in [("with_gender", "With gender", GREEN), ("without_gender", "Without gender", GREY)]:
    axs[0].plot([r["thr"] for r in sweep[key]], [r["disparate_impact"] for r in sweep[key]], marker="o", label=lab, color=col)
    axs[1].plot([r["thr"] for r in sweep[key]], [r["tpr_gap_pp"] for r in sweep[key]], marker="o", label=lab, color=col)
axs[0].axhline(0.8, color="#b33", ls="--", lw=0.8); axs[0].text(0.21, 0.81, "0.8 rule of thumb", color="#b33", fontsize=8)
axs[0].axhline(1.0, color="#999", lw=0.5)
axs[0].set_title("Disparate impact (women / men selection)"); axs[1].set_title("True-positive-rate gap, men - women (pp)")
for a in axs: a.set_xlabel("Decision threshold")
axs[0].legend(frameon=False); fig.tight_layout(); fig.savefig("figures/fig3_fairness.png", dpi=160); plt.close(fig)

# ------------------------------------------------------------------ artifacts
art = dict(
    meta=dict(source="FinAccess 2024 (reduced extract)", rows_raw=n_raw, rows_used=int(len(df)),
              minors_excluded=n_minors, threshold=THRESHOLD, label="digital_credit_usage",
              ages=AGE_ORDER, counties=COUNTIES, test_rows=int(len(test))),
    descriptive=dict(overall=overall, by_gender=by_gender, gap_pp=gap_pp, gap_ci=gap_ci,
                     by_age_gender=by_age_gender, by_county=by_county, county_spread=county_spread,
                     products=products, default_among_users=default_users, barriers=barriers),
    adjusted=dict(odds_ratio_women=or_est, ci=or_ci, odds_ratio_weighted=or_weighted),
    models=models, sweep=sweep)
json.dump(art, open("artifacts.json", "w"), indent=1)

print(f"rows used {len(df)} (dropped {n_minors} aged 16-17)")
print("weighted usage:", {k: round(v, 1) for k, v in by_gender.items()}, "gap", round(gap_pp, 1), "CI", [round(c, 1) for c in gap_ci])
print("adjusted OR women", round(or_est, 3), [round(c, 3) for c in or_ci], "weighted", round(or_weighted, 3))
print("county spread pp", round(county_spread, 1), by_county[0]["county"], by_county[-1]["county"])
for k, m in models.items():
    f = m["fairness"]
    print(k, "AUC", round(m["auc"], 3), "acc", round(m["accuracy"], 3), "DI", round(f["disparate_impact"], 3),
          "sel W/M", round(f["Woman"]["selection"], 3), round(f["Man"]["selection"], 3),
          "TPR gap", round(f["tpr_gap_pp"], 1), "FPR gap", round(f["fpr_gap_pp"], 1))
print("default among users", {k: round(v, 1) for k, v in default_users.items()})
print("barriers", barriers)
