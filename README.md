# 🏦 Loan Default Risk — Exploratory Data Analysis (Python)

An end-to-end exploratory data analysis project on a credit/loan dataset, identifying the key factors that correlate with loan defaults. Written in Python using Pandas and Matplotlib/Seaborn.

Relevant to anyone working in fintech, banking, or credit — and demonstrates the kind of data profiling and insight generation that underpins good BI and analytics work.

## Tools & Libraries
- Python 3.10+
- Pandas — data manipulation and cleaning
- Matplotlib & Seaborn — visualisation
- NumPy — numerical operations

## Dataset
Lending Club Loan Data — available on [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)

A real-world dataset with 2.2M loan records including loan amount, interest rate, employment info, credit history, and whether the loan was fully paid or charged off (defaulted).

## Project Structure

```
python_eda/
├── notebooks/
│   └── loan_eda.ipynb          # Main analysis notebook
├── scripts/
│   ├── 01_data_cleaning.py     # Null handling, type casting, feature engineering
│   ├── 02_eda.py               # Summary stats, distributions, correlations
│   └── 03_insights.py          # Key findings and visualisations
├── outputs/
│   └── charts/                 # Saved charts (PNG)
└── README.md
```

## Key Findings

- Loans graded **D, E, F** have a default rate **3.4x higher** than A/B grade loans
- **Debt-to-income ratio (DTI)** above 25% is the strongest single predictor of default
- Borrowers stating **"debt consolidation"** as loan purpose default at nearly double the rate of home improvement loans
- **Employment length under 1 year** correlates with a 22% higher default rate than 10+ year employees
- Interest rates above **18%** are associated with a 41% charge-off rate vs 6% below 10%

## Concepts Demonstrated
- Handling real-world messy data (nulls, mixed types, outliers)
- Feature engineering (binning, derived columns)
- Univariate and bivariate analysis
- Correlation heatmaps
- Grouped aggregations and cross-tabulations
- Clear, insight-driven visualisation
