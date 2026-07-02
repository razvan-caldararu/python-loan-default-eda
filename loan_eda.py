"""
loan_eda.py
Generates a realistic loan dataset and runs a full exploratory analysis.
Produces charts saved to an outputs/charts/ folder.

Run from Command Prompt:
    python loan_eda.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os

# ── SETUP ─────────────────────────────────────────────────────
np.random.seed(42)
os.makedirs("outputs/charts", exist_ok=True)
sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 150, "font.family": "sans-serif"})

print("Generating dataset...")

# ── GENERATE DATASET ──────────────────────────────────────────
N = 50_000

grades      = np.random.choice(["A","B","C","D","E","F"], N, p=[0.20,0.25,0.22,0.17,0.10,0.06])
grade_rate  = {"A":6.5,"B":10.2,"C":13.8,"D":17.5,"E":21.0,"F":25.5}
grade_default={"A":0.04,"B":0.08,"C":0.14,"D":0.22,"E":0.32,"F":0.42}

int_rates   = np.array([grade_rate[g]   for g in grades]) + np.random.normal(0, 1.5, N)
int_rates   = np.clip(int_rates, 5, 31).round(2)

base_default= np.array([grade_default[g] for g in grades])

# DTI influence
dti         = np.random.lognormal(2.8, 0.5, N).clip(0, 45).round(1)
dti_factor  = 1 + (dti - 15) * 0.012

# Employment length
emp_length  = np.random.choice(
    [0,1,2,3,4,5,6,7,8,9,10], N,
    p=[0.10,0.09,0.09,0.09,0.08,0.08,0.08,0.08,0.08,0.07,0.16]
)
emp_factor  = np.where(emp_length < 1, 1.25, np.where(emp_length >= 10, 0.85, 1.0))

# Loan purpose
purposes    = np.random.choice(
    ["debt_consolidation","home_improvement","small_business","major_purchase","medical","vacation"],
    N, p=[0.45, 0.20, 0.12, 0.10, 0.08, 0.05]
)
purpose_factor = {
    "debt_consolidation": 1.20,
    "home_improvement":   0.75,
    "small_business":     1.35,
    "major_purchase":     0.90,
    "medical":            1.10,
    "vacation":           1.05,
}
p_factor    = np.array([purpose_factor[p] for p in purposes])

# Final default probability
default_prob = np.clip(base_default * dti_factor * emp_factor * p_factor, 0.01, 0.90)
is_default   = np.random.binomial(1, default_prob).astype(int)

# Loan amounts
loan_amnt   = np.random.lognormal(9.5, 0.8, N).clip(1000, 40000).round(-2)
annual_inc  = np.random.lognormal(10.9, 0.6, N).clip(15000, 300000).round(0)

df = pd.DataFrame({
    "grade":        grades,
    "int_rate":     int_rates,
    "dti":          dti,
    "emp_length":   emp_length,
    "purpose":      purposes,
    "loan_amnt":    loan_amnt,
    "annual_inc":   annual_inc,
    "is_default":   is_default,
})

print(f"Dataset: {len(df):,} loans | Default rate: {df['is_default'].mean():.2%}\n")

# ── CHART 1: DEFAULT RATE BY GRADE ───────────────────────────
grade_summary = df.groupby("grade").agg(
    default_rate=("is_default","mean"),
    count=("is_default","count"),
    avg_rate=("int_rate","mean")
).reset_index().sort_values("grade")

fig, ax = plt.subplots(figsize=(9, 5))
colors = sns.color_palette("Blues_d", len(grade_summary))
bars = ax.bar(grade_summary["grade"], grade_summary["default_rate"]*100, color=colors)
for bar, rate in zip(bars, grade_summary["default_rate"]):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
            f"{rate:.1%}", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_title("Default Rate by Loan Grade", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Loan Grade", fontsize=11)
ax.set_ylabel("Default Rate (%)", fontsize=11)
ax.set_ylim(0, grade_summary["default_rate"].max()*115)
plt.tight_layout()
plt.savefig("outputs/charts/01_default_rate_by_grade.png")
plt.close()
print("✓ Chart 1: Default rate by grade")

# ── CHART 2: DEFAULT RATE BY DTI BUCKET ──────────────────────
df["dti_bucket"] = pd.cut(df["dti"], bins=[0,10,20,30,45],
                           labels=["Low\n(<10)","Mid\n(10-20)","High\n(20-30)","Very High\n(30+)"])
dti_summary = df.groupby("dti_bucket", observed=True)["is_default"].mean().reset_index()

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(dti_summary["dti_bucket"].astype(str), dti_summary["is_default"]*100,
              color=sns.color_palette("Reds_d", 4))
for bar, rate in zip(bars, dti_summary["is_default"]):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
            f"{rate:.1%}", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_title("Default Rate by Debt-to-Income Ratio (DTI)", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("DTI Bucket", fontsize=11)
ax.set_ylabel("Default Rate (%)", fontsize=11)
plt.tight_layout()
plt.savefig("outputs/charts/02_default_rate_by_dti.png")
plt.close()
print("✓ Chart 2: Default rate by DTI")

# ── CHART 3: DEFAULT RATE BY LOAN PURPOSE ────────────────────
purpose_summary = df.groupby("purpose")["is_default"].mean().sort_values(ascending=True)
clean_labels = [p.replace("_"," ").title() for p in purpose_summary.index]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(clean_labels, purpose_summary*100,
               color=sns.color_palette("Blues_d", len(purpose_summary)))
for bar, rate in zip(bars, purpose_summary):
    ax.text(bar.get_width()+0.2, bar.get_y()+bar.get_height()/2,
            f"{rate:.1%}", va="center", fontsize=10, fontweight="bold")
ax.set_title("Default Rate by Loan Purpose", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Default Rate (%)", fontsize=11)
ax.set_xlim(0, purpose_summary.max()*120)
plt.tight_layout()
plt.savefig("outputs/charts/03_default_rate_by_purpose.png")
plt.close()
print("✓ Chart 3: Default rate by purpose")

# ── CHART 4: CORRELATION HEATMAP ─────────────────────────────
num_cols = ["loan_amnt","int_rate","dti","annual_inc","emp_length","is_default"]
corr = df[num_cols].corr().round(2)

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, ax=ax, square=True, linewidths=0.5,
            cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig("outputs/charts/04_correlation_heatmap.png")
plt.close()
print("✓ Chart 4: Correlation heatmap")

# ── CHART 5: DEFAULT RATE BY EMPLOYMENT LENGTH ───────────────
emp_summary = df.groupby("emp_length")["is_default"].mean().reset_index()

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(emp_summary["emp_length"], emp_summary["is_default"]*100,
        marker="o", linewidth=2.5, markersize=8, color="#1D4ED8")
ax.fill_between(emp_summary["emp_length"], emp_summary["is_default"]*100,
                alpha=0.1, color="#1D4ED8")
ax.set_xticks(range(0, 11))
ax.set_xticklabels(["<1yr","1yr","2yr","3yr","4yr","5yr","6yr","7yr","8yr","9yr","10+yr"])
ax.set_title("Default Rate by Employment Length", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Employment Length", fontsize=11)
ax.set_ylabel("Default Rate (%)", fontsize=11)
plt.tight_layout()
plt.savefig("outputs/charts/05_default_rate_by_employment.png")
plt.close()
print("✓ Chart 5: Default rate by employment length")

# ── PRINT KEY FINDINGS ────────────────────────────────────────
print("\n" + "="*55)
print("KEY FINDINGS")
print("="*55)

grade_ab  = df[df["grade"].isin(["A","B"])]["is_default"].mean()
grade_def = df[df["grade"].isin(["D","E","F"])]["is_default"].mean()
print(f"\nGrade A/B default rate : {grade_ab:.2%}")
print(f"Grade D/E/F default rate: {grade_def:.2%}")
print(f"→ D-F loans default {grade_def/grade_ab:.1f}x more often than A-B")

low_dti  = df[df["dti"] <= 10]["is_default"].mean()
high_dti = df[df["dti"] >  25]["is_default"].mean()
print(f"\nDTI ≤ 10 default rate: {low_dti:.2%}")
print(f"DTI > 25 default rate: {high_dti:.2%}")
print(f"→ High DTI borrowers default {high_dti/low_dti:.1f}x more often")

dc = df[df["purpose"]=="debt_consolidation"]["is_default"].mean()
hi = df[df["purpose"]=="home_improvement"]["is_default"].mean()
print(f"\nDebt consolidation default rate: {dc:.2%}")
print(f"Home improvement default rate  : {hi:.2%}")
print(f"→ Debt consolidation defaults at {dc/hi:.1f}x the rate of home improvement")

short_emp = df[df["emp_length"] < 1]["is_default"].mean()
long_emp  = df[df["emp_length"] >= 10]["is_default"].mean()
print(f"\n<1 year employment default rate : {short_emp:.2%}")
print(f"10+ years employment default rate: {long_emp:.2%}")
print(f"→ Short-tenure borrowers default {short_emp/long_emp:.2f}x more often")

print(f"\n✓ All charts saved to outputs/charts/")
