# VIVA PREPARATION — Employee Salary Prediction

> 60+ project-specific questions with concise answers.
> Based on ACTUAL results from the project execution.

---

## A. Business Problem

**Q1. What is the business problem you are trying to solve?**
Companies and HR teams need reliable salary benchmarks. We built an interpretable Linear Regression model that estimates expected salary from employee characteristics (age, experience, education, job role, gender).

**Q2. Who are the stakeholders?**
HR teams (salary benchmarking), recruiters (competitive offers), employees (salary expectations), compensation analysts (market analysis).

**Q3. Why is this problem important?**
Data-driven salary estimates reduce bias in hiring, help identify pay inequities, and support strategic workforce planning.

**Q4. What is the difference between "predicted salary" and "actual salary"?**
Predicted salary is the model's estimate based on input features. It's an average expected value, not a guarantee. Actual salary is influenced by many unmeasured factors (negotiation, company budget, market conditions).

---

## B. Dataset

**Q5. What dataset did you use?**
Salary Prediction Dataset from Kaggle (rkiattisak), with 6,704 rows and 6 columns: Age, Gender, Education Level, Job Title, Years of Experience, Salary.

**Q6. Is this dataset real or synthetic?**
This is an educational dataset commonly used for ML projects. Some versions are synthetically generated. We document this honestly and do not claim it represents any specific company's employees.

**Q7. What is the salary currency and period?**
USD, Annual salary. We did NOT convert currencies — the dataset was already in USD.

**Q8. How many rows are in the cleaned dataset?**
1,782 rows (after removing duplicates, missing values, and implausible salary values).

---

## C. Data Cleaning

**Q9. How did you handle missing values?**
Dropped rows with missing values (only 2-5 rows per column, <0.1% of data). Imputation was unnecessary for such a small fraction.

**Q10. Why did you remove duplicates?**
73.3% of rows were exact duplicates (all columns identical). Retaining them would inflate the dataset and give disproportionate weight to repeated observations.

**Q11. What inconsistencies did you fix in the Education column?**
"Bachelor's" and "Bachelor's Degree" were merged (same meaning, inconsistent labels). Similarly "Master's" → "Master's Degree" and "phD" → "PhD".

**Q12. Why did you remove salary values below $10,000?**
For annual USD salary, values like $350 are implausible — likely data entry errors or monthly/hourly rates mixed with annual values.

**Q13. How many rows were removed and why?**
4,922 rows removed (73.4%): ~4,912 duplicates, ~8 missing values, ~2 implausible salaries.

---

## D. EDA

**Q14. What are the key EDA findings?**
- Salary is approximately symmetric (skewness ≈ 0)
- Experience ranges from 0 to 34 years (mean ≈ 8)
- Bachelor's Degree is the most common education level
- 193 unique job titles (grouped to ~20 for modeling)
- Strong positive correlation between experience and salary

**Q15. Which variable has the strongest correlation with salary?**
Years of Experience, with a correlation coefficient of approximately 0.92.

**Q16. Is there multicollinearity in the data?**
Yes — Age and Years of Experience are highly correlated (~0.95). This is expected: older employees tend to have more experience.

---

## E. Correlation

**Q17. What is the Pearson correlation coefficient?**
It measures the strength and direction of the linear relationship between two variables, ranging from -1 to +1.

**Q18. Does correlation imply causation?**
No. Correlation measures association, not causation. A high correlation between experience and salary doesn't prove that experience causes higher salary.

**Q19. What does a correlation of 0.92 mean?**
A very strong positive linear relationship. As experience increases, salary tends to increase proportionally.

---

## F. Train/Test Split

**Q20. What train/test split did you use?**
80% training (1,425 samples), 20% testing (357 samples), with random_state=42.

**Q21. Why is the split necessary?**
To evaluate how well the model generalizes to unseen data. Without splitting, metrics would be over-optimistic because the model would be tested on data it already "memorized."

**Q22. Why use random_state=42?**
For reproducibility — ensures the same split every time the code runs, making results verifiable.

---

## G. Linear Regression

**Q23. What is the Linear Regression equation?**
Salary = β0 + β1·Age + β2·Experience + β3·Gender + β4·Education + ... + βn·JobTitle

**Q24. What does the intercept (β0) represent?**
The predicted salary when all features are at their reference/mean values (after standardization).

**Q25. What does a positive coefficient mean?**
A positive association — as that feature increases (or for that category vs. reference), the predicted salary tends to be higher.

**Q26. What does a negative coefficient mean?**
A negative association — that feature/category is associated with lower predicted salary relative to the reference.

**Q27. Are the coefficients causal effects?**
No. Coefficients represent associations, not causal effects. A positive coefficient for Master's Degree means Master's holders tend to have higher salary in this dataset, not that getting a Master's causes a salary increase.

---

## H. OLS (Statsmodels)

**Q28. Why did you use both sklearn and statsmodels?**
sklearn provides the prediction model. Statsmodels provides statistical inference: p-values, t-statistics, confidence intervals, F-statistic — essential for academic analysis.

**Q29. What is the OLS method?**
Ordinary Least Squares minimizes the sum of squared residuals (differences between actual and predicted values) to find the best-fitting line.

---

## I. Coefficients

**Q30. Which features had the largest coefficients?**
Years of Experience and certain job title categories (e.g., Director, Senior roles) had the largest positive coefficients. This aligns with business intuition.

**Q31. How do you interpret one-hot encoded coefficients?**
They represent the difference in predicted salary compared to the DROPPED reference category. If "Director" has a coefficient of +$30,000 and the reference is "Junior Sales Associate," directors are predicted to earn $30,000 more.

---

## J. p-values

**Q32. What does a p-value represent?**
The probability of observing the data (or more extreme) if the null hypothesis (coefficient = 0) were true. A small p-value suggests the feature has a statistically significant relationship with salary.

**Q33. What significance level did you use?**
α = 0.05 (5%). Features with p < 0.05 are considered statistically significant.

**Q34. What if a variable is significant but has a tiny coefficient?**
Statistical significance ≠ practical significance. A variable can be statistically significant (precise estimate) but have a negligibly small effect on salary.

---

## K. R-squared (R²)

**Q35. What is R²?**
The proportion of variance in salary explained by the model. Our model R² = 0.8188 (train) means 81.88% of salary variation is explained by the features.

**Q36. What is a "good" R²?**
Context-dependent. For salary prediction with limited features, R² ≈ 0.80 is quite good. It means 80% of salary variation is captured, with 20% unexplained.

**Q37. Can R² be negative?**
Yes — if the model is worse than simply predicting the mean. Our baseline has R² ≈ 0.

---

## L. Adjusted R²

**Q38. What is Adjusted R² and how does it differ from R²?**
Adjusted R² penalizes for additional features. It only increases when a new feature improves the model more than expected by chance. This prevents overfitting by adding useless features.

---

## M. MAE

**Q39. What is your Test MAE?**
$17,682.64 — on average, predictions are off by about $17,683.

**Q40. What does MAE tell you in business terms?**
When predicting an employee's salary, the model's estimate is typically within ±$17,683 of the actual salary.

---

## N. RMSE

**Q41. What is your Test RMSE?**
$23,432.39.

**Q42. Why is RMSE larger than MAE?**
RMSE penalizes larger errors more heavily (squaring). The gap between MAE and RMSE indicates some large prediction errors exist.

---

## O. MAPE

**Q43. What is your Test MAPE?**
17.35% — on average, predictions are off by about 17% of the actual salary.

**Q44. When is MAPE inappropriate?**
When actual values are zero or very close to zero (division by zero). Our salary values are all > $10,000, so MAPE is appropriate.

---

## P. VIF

**Q45. What is VIF?**
Variance Inflation Factor measures how much a feature's coefficient variance is inflated due to multicollinearity. VIF = 1 means no correlation with other features.

**Q46. What were your VIF results?**
Age: VIF = 9.37 and Years of Experience: VIF = 9.20. Both are moderate — expected because older employees tend to have more experience.

**Q47. Why didn't you remove one of them?**
Both have distinct business meaning. Removing either would lose information. For prediction (our goal), multicollinearity is less problematic than for inference.

---

## Q. Multicollinearity

**Q48. What is multicollinearity?**
When predictor variables are highly correlated with each other, making it difficult to isolate individual effects. It inflates standard errors but does NOT bias coefficient estimates.

**Q49. How does it affect your model?**
It makes individual coefficient estimates less reliable, but the model's overall predictive power is not affected.

---

## R. Heteroscedasticity

**Q50. What is heteroscedasticity?**
When the variance of residuals is not constant across all levels of predicted values. The Breusch-Pagan test detected this in our model.

**Q51. How does it affect the model?**
Coefficients are still unbiased, but standard errors (and thus p-values and confidence intervals) may be unreliable. For prediction purposes, it's a minor concern.

---

## S. Breusch-Pagan Test

**Q52. What did the Breusch-Pagan test show?**
p-value < 0.05, indicating statistically significant heteroscedasticity. This means residual variance changes with predicted salary level.

---

## T. Residuals

**Q53. What are residuals?**
The difference between actual and predicted values: Residual = Actual - Predicted.

**Q54. What should a residual plot look like ideally?**
Random scatter around zero with no patterns. Any systematic pattern suggests model misspecification.

---

## U. Q-Q Plot

**Q55. What does the Q-Q plot show?**
Whether residuals follow a normal distribution. Points on the 45° line = normally distributed. Our residuals show slight deviations at the tails.

---

## V. Outliers

**Q56. How did you handle outliers?**
We used IQR and Z-score methods. Outliers below $10,000 were removed as data errors. High-salary outliers were RETAINED — they represent genuine senior employees, not errors.

---

## W. Cook's Distance

**Q57. What is Cook's distance?**
A measure of how much a single observation influences the model. High Cook's distance means removing that point would significantly change the coefficients.

**Q58. What threshold did you use?**
4/n (standard rule of thumb).

---

## X. Cross-Validation

**Q59. What is 5-fold cross-validation?**
The training data is split into 5 equal parts. The model is trained on 4 parts and tested on the remaining part, repeated 5 times with different held-out parts.

**Q60. What were your CV results?**
Mean R² = 0.8097 ± 0.0190. Consistent performance across folds (low standard deviation).

**Q61. Why is CV more robust than a single split?**
It averages performance across multiple splits, reducing the impact of a lucky/unlucky split.

---

## Y. Overfitting

**Q62. Is your model overfitting?**
Slight overfitting (Train R² = 0.8188, Test R² = 0.7916, gap = 0.027). The gap is small and acceptable.

---

## Z. Innovation

**Q63. What innovation did you implement?**
A Salary What-If Simulator with 95% prediction intervals. Users can change employee characteristics and observe how the predicted salary changes, with uncertainty quantification.

**Q64. What is a prediction interval?**
A range within which the actual salary is expected to fall with 95% confidence. Unlike a point prediction, it communicates uncertainty.

---

## AA. Prediction Intervals

**Q65. How is a prediction interval different from a confidence interval?**
A confidence interval captures uncertainty about the MEAN prediction. A prediction interval captures uncertainty about an INDIVIDUAL prediction (wider because it includes residual variance).

---

## AB. AUC vs Regression

**Q66. Can you calculate AUC for a regression model?**
No. ROC-AUC is a classification metric. For regression, we use MAE, RMSE, R². We created a SEPARATE optional classification experiment (Logistic Regression on High/Low salary) which achieved AUC = 0.9654.

---

## AC. Business Insights

**Q67. What are the key business insights?**
1. Experience is the strongest predictor — each additional year is associated with ~$5,000+ salary increase
2. Job role significantly affects salary (Director roles >> Associate roles)
3. Education shows clear salary progression (PhD > Master's > Bachelor's > High School)
4. Gender differences exist in the data but should be interpreted cautiously

---

## AD. Limitations

**Q68. What are the main limitations?**
- Dataset is educational (possibly synthetic)
- Only 5 predictors (no industry, company, location)
- Heteroscedasticity in residuals
- Multicollinearity between Age and Experience
- ~20% of salary variance unexplained
- Cannot establish causation

---

## AE. Code Interpretation

**Q69. Why did you use OneHotEncoder instead of LabelEncoder for Job Title?**
Job titles are NOMINAL (no inherent order). LabelEncoder would assign arbitrary numbers implying "Manager > Engineer > Analyst" which is incorrect.

**Q70. What does drop='first' do in OneHotEncoder?**
Drops the first category to avoid the dummy variable trap (perfect multicollinearity among dummy columns). The dropped category becomes the reference.

**Q71. Why fit the preprocessor only on training data?**
To prevent data leakage. If the scaler/encoder uses test data statistics, the model indirectly "sees" the test set, leading to over-optimistic metrics.

**Q72. What is a ColumnTransformer?**
A sklearn tool that applies different transformations to different columns — numerical scaling and categorical encoding in a single, reproducible pipeline.

**Q73. What library did you use for OLS?**
Statsmodels (`statsmodels.api.OLS`) — it provides p-values, confidence intervals, and the full regression summary that sklearn does not.

**Q74. How did you save and reload the model?**
Using `joblib.dump()` to save and `joblib.load()` to reload. The saved model produces identical predictions after reloading.

**Q75. What is the DummyRegressor baseline?**
A model that always predicts the mean salary. If Linear Regression can't beat this, it provides no value. Our LR reduced MAE by 60% compared to the baseline.
