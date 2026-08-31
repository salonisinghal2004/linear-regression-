# PRESENTATION OUTLINE — Employee Salary Prediction

> Designed for an 8–10 minute presentation.
> Select strongest visualizations. Do not show every graph.

---

## Slide Structure & Speaking Time

### Slide 1: Title (30 seconds)
- **Title:** Employee Salary Prediction Using Multiple Linear Regression
- **Team:** [Group Number, Members]
- **Course:** End-Term Group Project

### Slide 2: Business Problem & Objective (1 minute)
- Companies need salary benchmarks
- Objective: Build interpretable model to estimate salary
- Research questions (2-3 key ones)
- **Key point:** Model estimates, not determines, salary

### Slide 3: Dataset Overview (45 seconds)
- Source: Kaggle Salary Prediction Dataset
- 6,704 raw rows → 1,782 after cleaning
- 5 features: Age, Gender, Education, Job Title, Experience
- Target: Annual Salary (USD)
- Show the dataset documentation table

### Slide 4: Data Cleaning Summary (45 seconds)
- Education label fixes
- Duplicate removal (73.3%)
- Missing value handling
- Outlier investigation (salary < $10,000 removed)
- **Visual:** Before/After table

### Slide 5: Key EDA Findings (1.5 minutes)
- **Visual 1:** Experience vs. Salary scatter plot (08_experience_vs_salary.png)
- **Visual 2:** Education vs. Salary box plot (11_education_vs_salary.png)
- **Visual 3:** Correlation heatmap (06_correlation_heatmap.png)
- Key insight: Experience is the strongest predictor (r ≈ 0.92)

### Slide 6: Model Building (1 minute)
- Preprocessing: ColumnTransformer + Pipeline
- OneHotEncoder for categorical (not label encoding — explain why)
- StandardScaler for numerical
- Train/Test: 80/20 split
- **Algorithm:** Multiple Linear Regression

### Slide 7: Model Results (1.5 minutes)
- **Visual:** Actual vs. Predicted plot (15_actual_vs_predicted.png)
- Metrics table:
  - Baseline MAE: $44,348 → LR MAE: $17,683 (60% reduction!)
  - Train R² = 0.8188, Test R² = 0.7916
  - Cross-validation R² = 0.8097 ± 0.019
- Compare with baseline to prove value

### Slide 8: Diagnostics & Assumptions (1 minute)
- VIF: Age (9.37), Experience (9.20) — moderate, retained
- Assumption table: linearity ✅, homoscedasticity ❌, normality ❌
- **Visual:** Q-Q plot or residual plot
- Honest assessment: not all assumptions satisfied

### Slide 9: Innovation — What-If Simulator (1 minute)
- Demo the prediction scenarios
- Show prediction intervals
- **Visual:** What-if analysis chart (22_what_if_analysis.png)
- Key point: Uncertainty quantification is important

### Slide 10: Business Insights & Recommendations (1 minute)
- Experience is the strongest salary driver
- Job role matters significantly
- Education shows clear progression
- Recommendations for HR teams and employees
- **Disclaimer:** Correlation ≠ causation

### Slide 11: Limitations & Conclusion (45 seconds)
- Top 3 limitations
- Overall conclusion: Model explains ~80% of salary variance
- Linear Regression is competitive with complex models
- Future work: more features, non-linear models

---

## Tips for Delivery
1. Start confident — state the problem clearly
2. Don't read from slides — use keywords
3. When showing a graph, say "what it shows" before "what it means"
4. If asked about assumptions, be honest — "heteroscedasticity was detected"
5. Use "associated with" not "causes"
6. Know your numbers: R²=0.8188, MAE=$17,683, 1,782 rows
7. Be ready to explain why you chose Linear Regression over Random Forest
   (Answer: interpretability, project requirement, competitive performance)

---

## Strongest Visualizations (Use These)
1. `08_experience_vs_salary.png` — shows the core relationship
2. `06_correlation_heatmap.png` — numeric relationships at a glance
3. `11_education_vs_salary.png` — education impact
4. `15_actual_vs_predicted.png` — model performance
5. `22_what_if_analysis.png` — innovation showcase
6. `19_coefficient_plot.png` — feature importance
