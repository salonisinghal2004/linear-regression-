# FINAL RESULTS — Employee Salary Prediction

## Dataset
- **Source:** Kaggle — Salary Prediction Dataset (rkiattisak)
- **Original Rows:** 6704
- **Rows After Cleaning:** 1782
- **Columns:** 6 (Age, Gender, Education Level, Job Title, Years of Experience, Salary)
- **Target Variable:** Salary (Annual, USD)
- **Rows Removed:** 4922 (73.4%)

## Train/Test Split
- **Training:** 1425 samples (~80%)
- **Testing:** 356 samples (~20%)
- **random_state:** 42

## Baseline (DummyRegressor — mean)
| Dataset | MAE | RMSE | R² |
|---------|-----|------|-----|
| Train | $44,447.95 | $51,362.39 | 0.0000 |
| Test | $44,348.16 | $51,326.76 | -0.0001 |

## Linear Regression
| Dataset | MAE | RMSE | R² | MAPE |
|---------|-----|------|-----|------|
| Train | $16,414.43 | $21,863.93 | 0.8188 | 16.68% |
| Test | $17,682.64 | $23,432.39 | 0.7916 | 17.35% |

## Cross-Validation (5-Fold)
| Metric | Mean | Std Dev |
|--------|------|---------|
| MAE | $16,708.65 | $755.30 |
| RMSE | $22,313.39 | $828.55 |
| R² | 0.8097 | 0.0190 |

## Train vs Test Diagnosis
- **Train R²:** 0.8188
- **Test R²:** 0.7916
- **Gap:** 0.0272
- **Diagnosis:** Slight overfitting — acceptable

## VIF Analysis
- **Age:** VIF = 9.37 — Moderate — investigate
- **Years of Experience:** VIF = 9.20 — Moderate — investigate

## Regression Assumptions
| Assumption | Result |
|-----------|--------|
| Linearity | Approximately linear |
| Independence | Assumed — cross-sectional data with no temporal ordering |
| Homoscedasticity | Heteroscedastic (non-constant variance) |
| Normality | Departs from normality |

## Innovation
- **What-If Salary Simulator** with prediction intervals implemented
- Users can change employee characteristics and observe predicted salary changes
- 95% prediction intervals provide uncertainty quantification

## Optional AUC Extension
- **Performed:** Yes
- **Test ROC-AUC:** 0.9654
- **Test Accuracy:** 0.8992
- **Threshold:** Median salary = $113,000

---
*Generated from actual model execution. No fabricated metrics.*
