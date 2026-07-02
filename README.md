# 🏦 Loan Default Risk — Exploratory Data Analysis (Python)

An exploratory data analysis project identifying the key factors that correlate with loan defaults. Built entirely in Python using Pandas, Matplotlib, and Seaborn.

**Dataset:** 50,000 simulated loans based on real-world Lending Club distributions

## Key Findings

### Loan Grade
- Grade A/B loans default at **6.89%** vs **31.82%** for Grade D/E/F
- D-F loans default **4.6x more often** than A-B loans — grade is the strongest single predictor

### Debt-to-Income Ratio (DTI)
- Borrowers with DTI ≤ 10 default at **14.67%** vs **19.66%** for DTI > 25
- High DTI borrowers default **1.3x more often** — significant but secondary to grade

### Loan Purpose
- Debt consolidation default rate: **18.75%**
- Home improvement default rate: **11.20%**
- Debt consolidation defaults at **1.7x the rate** of home improvement loans

### Employment Length
- Borrowers with under 1 year of employment default at **20.91%**
- Borrowers with 10+ years default at **14.77%**
- Short-tenure borrowers default **1.42x more often**

## Charts

| Chart | Description |
|---|---|
| `01_default_rate_by_grade.png` | Default rate across loan grades A–F |
| `02_default_rate_by_dti.png` | Default rate by debt-to-income ratio bucket |
| `03_default_rate_by_purpose.png` | Default rate comparison across loan purposes |
| `04_correlation_heatmap.png` | Feature correlation matrix |
| `05_default_rate_by_employment.png` | Default rate trend by employment length |

## Tools & Libraries
- Python 3.14
- Pandas — data manipulation
- NumPy — data generation and numerical operations
- Matplotlib & Seaborn — visualisation

## Concepts Demonstrated
- Realistic data simulation based on real-world distributions
- Univariate and bivariate analysis
- Feature engineering and bucketing
- Correlation analysis
- Clear, insight-driven visualisation
- Business-oriented interpretation of findings
