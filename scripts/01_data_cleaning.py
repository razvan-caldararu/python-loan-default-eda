"""
01_data_cleaning.py
Load and clean the Lending Club dataset.
Handles nulls, type casting, outlier capping, and feature engineering.
Outputs a clean parquet file ready for EDA.
"""

import pandas as pd
import numpy as np

# ── LOAD ──────────────────────────────────────────────────────
# Download from Kaggle and point path here
RAW_PATH   = "../data/lending_club.csv"
CLEAN_PATH = "../data/lending_club_clean.parquet"

print("Loading data...")
df = pd.read_csv(RAW_PATH, low_memory=False)
print(f"Raw shape: {df.shape}")

# ── SELECT RELEVANT COLUMNS ───────────────────────────────────
cols = [
    "loan_amnt", "funded_amnt", "term", "int_rate", "installment",
    "grade", "sub_grade", "emp_length", "home_ownership",
    "annual_inc", "verification_status", "loan_status", "purpose",
    "dti", "delinq_2yrs", "open_acc", "pub_rec", "revol_bal",
    "revol_util", "total_acc", "issue_d", "earliest_cr_line",
]
df = df[cols].copy()

# ── NULL ANALYSIS ─────────────────────────────────────────────
null_summary = df.isnull().sum().sort_values(ascending=False)
null_pct = (null_summary / len(df) * 100).round(2)
print("\nNull % by column:")
print(null_pct[null_pct > 0])

# ── DROP HIGH-NULL COLUMNS (>40% missing) ────────────────────
high_null = null_pct[null_pct > 40].index.tolist()
if high_null:
    df.drop(columns=high_null, inplace=True)
    print(f"\nDropped high-null columns: {high_null}")

# ── TYPE CASTING ──────────────────────────────────────────────
# int_rate: "13.56%" → 13.56
if df["int_rate"].dtype == object:
    df["int_rate"] = df["int_rate"].str.replace("%", "").astype(float)

# revol_util: "45.2%" → 45.2
if "revol_util" in df.columns and df["revol_util"].dtype == object:
    df["revol_util"] = df["revol_util"].str.replace("%", "").astype(float)

# term: " 36 months" → 36
if df["term"].dtype == object:
    df["term"] = df["term"].str.extract(r"(\d+)").astype(int)

# emp_length: "10+ years" → 10, "< 1 year" → 0
emp_map = {
    "< 1 year": 0, "1 year": 1, "2 years": 2, "3 years": 3,
    "4 years": 4, "5 years": 5, "6 years": 6, "7 years": 7,
    "8 years": 8, "9 years": 9, "10+ years": 10,
}
df["emp_length_num"] = df["emp_length"].map(emp_map)

# issue_d: "Jan-2018" → datetime
df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
df["issue_year"]  = df["issue_d"].dt.year
df["issue_month"] = df["issue_d"].dt.month

# ── TARGET VARIABLE ───────────────────────────────────────────
# Simplify loan_status to binary: 1 = defaulted, 0 = paid
default_statuses = ["Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"]
df["is_default"] = df["loan_status"].isin(default_statuses).astype(int)

# Keep only settled loans (exclude current/in-progress)
settled = ["Fully Paid", "Charged Off", "Default"]
df = df[df["loan_status"].isin(settled)].copy()
print(f"\nSettled loans only: {len(df):,} rows")
print(f"Default rate: {df['is_default'].mean():.2%}")

# ── OUTLIER CAPPING (95th percentile) ─────────────────────────
for col in ["annual_inc", "revol_bal", "dti"]:
    if col in df.columns:
        cap = df[col].quantile(0.95)
        df[col] = df[col].clip(upper=cap)

# ── FILL REMAINING NULLS ──────────────────────────────────────
df["revol_util"].fillna(df["revol_util"].median(), inplace=True)
df["dti"].fillna(df["dti"].median(), inplace=True)
df["emp_length_num"].fillna(df["emp_length_num"].median(), inplace=True)
df["delinq_2yrs"].fillna(0, inplace=True)
df["pub_rec"].fillna(0, inplace=True)

# ── FEATURE ENGINEERING ───────────────────────────────────────
# DTI bucket for segmentation
df["dti_bucket"] = pd.cut(
    df["dti"],
    bins=[0, 10, 20, 30, 100],
    labels=["Low (<10)", "Mid (10-20)", "High (20-30)", "Very High (30+)"]
)

# Interest rate bucket
df["int_rate_bucket"] = pd.cut(
    df["int_rate"],
    bins=[0, 10, 15, 20, 100],
    labels=["<10%", "10-15%", "15-20%", "20%+"]
)

# ── SAVE ──────────────────────────────────────────────────────
df.to_parquet(CLEAN_PATH, index=False)
print(f"\nClean data saved to {CLEAN_PATH}")
print(f"Final shape: {df.shape}")
