# Employee Salary Prediction Using Multiple Linear Regression

## Project Title
**Employee Salary Prediction Using Multiple Linear Regression**

*End-Term Group Project*

**Group Number:** [ENTER GROUP NUMBER]

**Roll Numbers and Names:**
- [ENTER MEMBER 1 — ROLL NUMBER — NAME]
- [ENTER MEMBER 2 — ROLL NUMBER — NAME]
- [ENTER MEMBER 3 — ROLL NUMBER — NAME]
- [ENTER MEMBER 4 — ROLL NUMBER — NAME]

---

## Problem Statement
Companies and HR teams need reliable salary benchmarks to understand how employee characteristics such as experience, job role, and education are associated with compensation. This project builds an interpretable Multiple Linear Regression model that estimates expected salary from employee career and education characteristics.

## Objective
Build a transparent, interpretable regression model to predict employee salary based on observable career attributes, and derive actionable business insights for HR decision-making.

## Dataset
- **Source:** Kaggle — Salary Prediction Dataset (rkiattisak)
- **URL:** https://www.kaggle.com/datasets/rkiattisak/salary-prediction-dataset
- **GitHub Mirror:** https://raw.githubusercontent.com/Pranjali1049/Salary_Prediction/main/Salary_Data.csv
- **Records:** 6,704 (raw), 1,782 (after cleaning)
- **Features:** Age, Gender, Education Level, Job Title, Years of Experience
- **Target:** Annual Salary (USD)

### Dataset Description Table
| Feature | Type | Meaning | Role |
|---------|------|---------|------|
| Age | Numerical | Employee age in years | Predictor |
| Gender | Categorical (Nominal) | Employee gender | Predictor |
| Education Level | Categorical (Ordinal) | Highest education attained | Predictor |
| Job Title | Categorical (Nominal) | Current role/position | Predictor |
| Years of Experience | Numerical | Total professional experience | Predictor |
| Salary | Numerical (Continuous) | Annual salary in USD | Target |

## Methodology

### Data Cleaning
- Fixed education label inconsistencies ("Bachelor's" → "Bachelor's Degree", "phD" → "PhD")
- Removed rows with missing values (< 0.1% of data)
- Removed 4,912 exact duplicate rows
- Removed salary values < $10,000 (implausible annual salary)
- Grouped rare job titles (< 30 occurrences) into "Other" category

### Exploratory Data Analysis
- **27 visualizations** covering univariate, bivariate, and correlation analysis
- Key finding: Years of Experience has the strongest correlation with Salary
- Education level shows clear salary progression: High School < Bachelor's < Master's < PhD
- Age and Experience are highly correlated (multicollinearity concern addressed)

### Preprocessing
- **ColumnTransformer** + **Pipeline** architecture
- StandardScaler for numerical features
- OneHotEncoder (drop='first') for categorical features
- All preprocessing fitted ONLY on training data (no leakage)

### Linear Regression
- Primary model: `sklearn.linear_model.LinearRegression`
- Statistical analysis: `statsmodels.api.OLS` for p-values and confidence intervals
- VIF analysis for multicollinearity
- Full regression assumption testing

## Key Results

### Model Performance
| Model | Dataset | MAE | RMSE | R² |
|-------|---------|-----|------|-----|
| Baseline (Mean) | Test | $44,348 | $51,327 | -0.0001 |
| **Linear Regression** | **Train** | **$16,414** | **$21,864** | **0.8188** |
| **Linear Regression** | **Test** | **$17,683** | **$23,432** | **0.7916** |

### Cross-Validation (5-Fold)
| Metric | Mean | Std Dev |
|--------|------|---------|
| MAE | $16,709 | $755 |
| RMSE | $22,313 | $829 |
| R² | 0.8097 | 0.0190 |

### VIF Analysis
- Age: VIF = 9.37 (moderate — expected correlation with experience)
- Years of Experience: VIF = 9.20 (moderate — retained for business meaning)

### Regression Assumptions
| Assumption | Result |
|-----------|--------|
| Linearity | Approximately linear |
| Independence | Assumed (cross-sectional data) |
| Homoscedasticity | Heteroscedastic |
| Normality | Departs from normality |

## Innovation
**Salary What-If Simulator with Prediction Intervals** — an interactive tool that lets users change employee characteristics and observe predicted salary changes with 95% prediction intervals.

## Limitations
- Dataset is educational/synthetic — may not represent real-world salary distributions
- Limited to 5 predictors (no industry, company, location, job switches)
- Heteroscedasticity detected — standard errors may be unreliable
- Multicollinearity between Age and Experience
- Model explains ~80% of salary variance — 20% unexplained

## Installation

```bash
# Clone or download the project
cd employee_salary_prediction

# Install dependencies
pip install -r requirements.txt

# Run the complete analysis pipeline
python main.py

# Run automated validation
python validate.py

# Launch interactive prediction app
streamlit run app.py
```

## File Structure
```
employee_salary_prediction/
├── data/
│   ├── raw/Salary_Data.csv
│   └── processed/cleaned_salary_data.csv
├── src/
│   ├── __init__.py
│   ├── data_collection.py
│   ├── data_cleaning.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── regression.py
│   ├── diagnostics.py
│   ├── evaluation.py
│   ├── prediction.py
│   └── utils.py
├── models/
│   ├── linear_regression_model.joblib
│   ├── preprocessing_pipeline.joblib
│   └── feature_names.joblib
├── visualizations/ (27 PNG files)
├── reports/
│   ├── FINAL_RESULTS.md
│   ├── PROJECT_REPORT.md
│   ├── VIVA_PREPARATION.md
│   ├── PROJECT_CHEAT_SHEET.md
│   └── PRESENTATION_OUTLINE.md
├── app.py
├── main.py
├── validate.py
├── requirements.txt
└── README.md
```

## References
1. Kaggle Salary Prediction Dataset: https://www.kaggle.com/datasets/rkiattisak/salary-prediction-dataset
2. Scikit-learn Documentation: https://scikit-learn.org/stable/
3. Statsmodels Documentation: https://www.statsmodels.org/stable/
4. James, G., Witten, D., Hastie, T., & Tibshirani, R. (2013). *An Introduction to Statistical Learning*. Springer.
5. Montgomery, D.C., Peck, E.A., & Vining, G.G. (2012). *Introduction to Linear Regression Analysis*. Wiley.
