"""
02_eda.py
Exploratory Data Analysis on the cleaned Lending Club dataset.
Produces summary statistics and correlation analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ── SETUP ─────────────────────────────────────────────────────
df = pd.read_parquet("../data/lending_club_clean.parquet")
os.makedirs("../outputs/charts", exist_ok=True)

sns.set_theme(style="whitegrid", palette="Blues_d")
plt.rcParams.update({"figure.dpi": 150, "font.family": "sans-serif"})

print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)
print(f"Total records : {len(df):,}")
print(f"Default rate  : {df['is_default'].mean():.2%}")
print(f"Date range    : {df['issue_d'].min().date()} → {df['issue_d'].max().date()}")
print()

# ── SUMMARY STATS — NUMERIC COLUMNS ──────────────────────────
print("NUMERIC SUMMARY:")
print(df[["loan_amnt", "int_rate", "annual_inc", "dti", "revol_util"]].describe().round(2))

# ── DEFAULT RATE BY GRADE ─────────────────────────────────────
grade_summary = df.groupby("grade").agg(
    total=("is_default", "count"),
    defaults=("is_default", "sum"),
    default_rate=("is_default", "mean"),
    avg_int_rate=("int_rate", "mean"),
).reset_index().sort_values("grade")

print("\nDEFAULT RATE BY LOAN GRADE:")
print(grade_summary.to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(grade_summary["grade"], grade_summary["default_rate"] * 100,
              color=sns.color_palette("Blues_d", len(grade_summary)))
ax.set_title("Default Rate by Loan Grade", fontsize=14, fontweight="bold")
ax.set_xlabel("Loan Grade")
ax.set_ylabel("Default Rate (%)")
for bar, rate in zip(bars, grade_summary["default_rate"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
            f"{rate:.1%}", ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.savefig("../outputs/charts/default_rate_by_grade.png")
plt.close()
print("Chart saved: default_rate_by_grade.png")

# ── DEFAULT RATE BY DTI BUCKET ────────────────────────────────
dti_summary = df.groupby("dti_bucket", observed=True).agg(
    default_rate=("is_default", "mean"),
    count=("is_default", "count"),
).reset_index()

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(dti_summary["dti_bucket"].astype(str), dti_summary["default_rate"] * 100,
       color=sns.color_palette("Reds_d", len(dti_summary)))
ax.set_title("Default Rate by Debt-to-Income Ratio", fontsize=14, fontweight="bold")
ax.set_xlabel("DTI Bucket")
ax.set_ylabel("Default Rate (%)")
plt.tight_layout()
plt.savefig("../outputs/charts/default_rate_by_dti.png")
plt.close()
print("Chart saved: default_rate_by_dti.png")

# ── CORRELATION HEATMAP ───────────────────────────────────────
numeric_cols = ["loan_amnt", "int_rate", "dti", "annual_inc",
                "revol_util", "open_acc", "delinq_2yrs", "is_default"]
corr = df[numeric_cols].corr().round(2)

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, ax=ax, square=True, linewidths=0.5)
ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("../outputs/charts/correlation_heatmap.png")
plt.close()
print("Chart saved: correlation_heatmap.png")

# ── DEFAULT RATE BY LOAN PURPOSE ─────────────────────────────
purpose_summary = (
    df.groupby("purpose")["is_default"]
    .agg(["mean", "count"])
    .rename(columns={"mean": "default_rate", "count": "loans"})
    .query("loans >= 500")
    .sort_values("default_rate", ascending=False)
)

fig, ax = plt.subplots(figsize=(11, 6))
ax.barh(purpose_summary.index, purpose_summary["default_rate"] * 100,
        color=sns.color_palette("Blues_d", len(purpose_summary)))
ax.set_title("Default Rate by Loan Purpose (min 500 loans)", fontsize=14, fontweight="bold")
ax.set_xlabel("Default Rate (%)")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig("../outputs/charts/default_rate_by_purpose.png")
plt.close()
print("Chart saved: default_rate_by_purpose.png")

print("\nEDA complete. Charts saved to outputs/charts/")
