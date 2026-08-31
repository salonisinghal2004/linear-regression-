# PROJECT CHEAT SHEET — Employee Salary Prediction

> Quick-reference card with ACTUAL results from the project execution.
> Use this during viva preparation.

---

## Project at a Glance

| Item | Value |
|------|-------|
| **Objective** | Predict employee salary using Multiple Linear Regression |
| **Algorithm** | Linear Regression (sklearn + statsmodels OLS) |
| **Dataset** | Salary Prediction Dataset (Kaggle, rkiattisak) |
| **Original Rows** | 6,704 |
| **Cleaned Rows** | 1,782 |
| **Features** | Age, Gender, Education Level, Job Title, Years of Experience |
| **Target** | Salary (Annual, USD) |
| **Salary Range** | $10,000 – $250,000 |
| **Salary Mean** | ~$113,000 |

---

## Model Formula
```
Salary = β0 + β1·Age(scaled) + β2·Experience(scaled) + β3·Gender_Male 
         + β4·Education_Masters + β5·Education_PhD + β6·Education_HighSchool
         + β7·JobTitle_DataScientist + ... + βn·JobTitle_Other
```

---

## Preprocessing Flow
```
Raw Data → Strip whitespace → Fix education labels → Drop missing
→ Remove duplicates → Remove implausible salary → Group rare job titles
→ Train/Test Split (80/20) → ColumnTransformer:
    Numerical:   SimpleImputer(median) → StandardScaler
    Categorical: SimpleImputer(most_freq) → OneHotEncoder(drop='first')
→ Fit on TRAIN only → Transform both sets
```

---

## Key Metrics (ACTUAL)

### Linear Regression
| Metric | Train | Test |
|--------|-------|------|
| **MAE** | $16,414 | $17,683 |
| **RMSE** | $21,864 | $23,432 |
| **R²** | 0.8188 | 0.7916 |
| **MAPE** | 16.68% | 17.35% |

### Baseline (Predict Mean)
| Metric | Train | Test |
|--------|-------|------|
| MAE | $44,448 | $44,348 |
| R² | 0.0000 | -0.0001 |

### Cross-Validation (5-Fold)
| Metric | Mean ± Std |
|--------|-----------|
| MAE | $16,709 ± $755 |
| RMSE | $22,313 ± $829 |
| R² | 0.8097 ± 0.0190 |

**LR beats baseline by 60% MAE reduction.**

---

## VIF Findings
| Feature | VIF | Issue |
|---------|-----|-------|
| Age | 9.37 | Moderate (correlated with Experience) |
| Years of Experience | 9.20 | Moderate (correlated with Age) |

**Decision:** Retained both — distinct business meaning, prediction not affected.

---

## Assumption Findings
| Assumption | Result | Impact |
|-----------|--------|--------|
| Linearity | ✅ Approximately linear | Model structure appropriate |
| Independence | ✅ Cross-sectional | No concern |
| Homoscedasticity | ❌ Heteroscedastic | Std errors unreliable |
| Normality | ❌ Departs from normal | CLT mitigates for large N |
| Multicollinearity | ⚠️ Moderate (Age-Exp) | Retained, prediction OK |

---

## Innovation
**Salary What-If Simulator** with 95% prediction intervals.
- Users change employee characteristics → see predicted salary change
- Prediction intervals communicate uncertainty
- Formula: ŷ ± t × s × √(1 + x₀ᵀ(XᵀX)⁻¹x₀)

---

## Business Insights
1. **Experience** is the #1 salary predictor (correlation ≈ 0.92)
2. **Job role** significantly differentiates salary (Director >> Associate)
3. **Education** shows clear progression (PhD > Master's > Bachelor's > High School)
4. Model explains ~80% of salary variance — useful for benchmarking
5. Remaining 20% likely depends on unmeasured factors (company, location, negotiation)

---

## Limitations (Top 5)
1. Dataset is educational/synthetic — limited generalizability
2. Only 5 predictors — missing industry, company, location
3. Heteroscedasticity detected — affects inference quality
4. Cannot establish causation — only association
5. Model trained on specific data distribution — may not generalize to other markets

---

## Optional AUC Extension
| Metric | Value |
|--------|-------|
| Test AUC | 0.9654 |
| Test Accuracy | 89.92% |
| Threshold | Median salary ($113,000) |
| Classifier | Logistic Regression (SEPARATE from main model) |

---

## Key Commands
```bash
python main.py          # Run complete pipeline
python validate.py      # Run 18 automated checks
streamlit run app.py    # Launch interactive demo
```
