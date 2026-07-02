"""
03_insights.py
Quantifies and prints the key findings from the EDA.
Run after 02_eda.py.
"""

import pandas as pd
import numpy as np

df = pd.read_parquet("../data/lending_club_clean.parquet")

print("=" * 60)
print("KEY FINDINGS — LOAN DEFAULT RISK ANALYSIS")
print("=" * 60)

# ── FINDING 1: Grade D-F vs A-B default rate ─────────────────
high_grade = df[df["grade"].isin(["A", "B"])]["is_default"].mean()
low_grade  = df[df["grade"].isin(["D", "E", "F"])]["is_default"].mean()
multiplier = low_grade / high_grade
print(f"\n1. LOAN GRADE")
print(f"   A/B grade default rate : {high_grade:.2%}")
print(f"   D/E/F grade default rate: {low_grade:.2%}")
print(f"   → D-F loans default {multiplier:.1f}x more often than A-B loans")

# ── FINDING 2: DTI > 25 ───────────────────────────────────────
low_dti  = df[df["dti"] <= 25]["is_default"].mean()
high_dti = df[df["dti"] >  25]["is_default"].mean()
print(f"\n2. DEBT-TO-INCOME RATIO")
print(f"   DTI ≤ 25 default rate: {low_dti:.2%}")
print(f"   DTI > 25 default rate: {high_dti:.2%}")
print(f"   → High DTI borrowers are {high_dti/low_dti:.1f}x more likely to default")

# ── FINDING 3: Purpose — debt consolidation vs home improvement
purpose_rates = df.groupby("purpose")["is_default"].mean()
if "debt_consolidation" in purpose_rates and "home_improvement" in purpose_rates:
    dc = purpose_rates["debt_consolidation"]
    hi = purpose_rates["home_improvement"]
    print(f"\n3. LOAN PURPOSE")
    print(f"   Debt consolidation default rate: {dc:.2%}")
    print(f"   Home improvement default rate  : {hi:.2%}")
    print(f"   → Debt consolidation defaults at {dc/hi:.1f}x the rate of home improvement")

# ── FINDING 4: Employment length ──────────────────────────────
short_emp = df[df["emp_length_num"] <= 1]["is_default"].mean()
long_emp  = df[df["emp_length_num"] >= 10]["is_default"].mean()
print(f"\n4. EMPLOYMENT LENGTH")
print(f"   < 1 year employment default rate : {short_emp:.2%}")
print(f"   10+ years employment default rate: {long_emp:.2%}")
print(f"   → Short-tenure borrowers default {short_emp/long_emp:.2f}x more often")

# ── FINDING 5: Interest rate bands ───────────────────────────
low_rate  = df[df["int_rate"] < 10]["is_default"].mean()
high_rate = df[df["int_rate"] > 18]["is_default"].mean()
print(f"\n5. INTEREST RATE")
print(f"   Below 10% interest default rate: {low_rate:.2%}")
print(f"   Above 18% interest default rate: {high_rate:.2%}")
print(f"   → High-rate loans charge off at {high_rate/low_rate:.1f}x the rate of low-rate loans")

# ── SUMMARY TABLE ─────────────────────────────────────────────
print(f"\n{'=' * 60}")
print("SUMMARY: DEFAULT RATE BY SEGMENT")
print(f"{'=' * 60}")
segments = {
    "Grade A/B":          df[df["grade"].isin(["A","B"])]["is_default"].mean(),
    "Grade D/E/F":        df[df["grade"].isin(["D","E","F"])]["is_default"].mean(),
    "DTI ≤ 25":           df[df["dti"] <= 25]["is_default"].mean(),
    "DTI > 25":           df[df["dti"] >  25]["is_default"].mean(),
    "Emp < 1 year":       df[df["emp_length_num"] <= 1]["is_default"].mean(),
    "Emp 10+ years":      df[df["emp_length_num"] >= 10]["is_default"].mean(),
    "Interest < 10%":     df[df["int_rate"] < 10]["is_default"].mean(),
    "Interest > 18%":     df[df["int_rate"] > 18]["is_default"].mean(),
    "Overall":            df["is_default"].mean(),
}
for label, rate in segments.items():
    bar = "█" * int(rate * 100)
    print(f"  {label:<22} {rate:.2%}  {bar}")
