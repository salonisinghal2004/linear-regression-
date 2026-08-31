# END-TERM GROUP PROJECT REPORT
## Employee Salary Prediction Using Multiple Linear Regression

**Group Number:** [ENTER GROUP NUMBER]  
**Submitted By:**  
1. [Name 1] - [Roll Number 1]  
2. [Name 2] - [Roll Number 2]  
3. [Name 3] - [Roll Number 3]  
4. [Name 4] - [Roll Number 4]  

---

### TABLE OF CONTENTS
1. [Business Problem & Objective](#1-business-problem--objective)
2. [Dataset, Data Understanding & Source](#2-dataset-data-understanding--source)
3. [Exploratory Data Analysis (EDA)](#3-exploratory-data-analysis-eda)
4. [Data Preparation & Cleaning](#4-data-preparation--cleaning)
5. [Choice of Algorithm](#5-choice-of-algorithm)
6. [Model Building & Interpretation](#6-model-building--interpretation)
7. [Model Evaluation & Diagnostics](#7-model-evaluation--diagnostics)
8. [Business Insights & Recommendations](#8-business-insights--recommendations)
9. [New Concept / Innovation](#9-new-concept--innovation)
10. [Limitations & Conclusion](#10-limitations--conclusion)
11. [References](#11-references)

---

## 1. Business Problem & Objective

**Business Problem:**  
Companies, HR departments, and recruiters face ongoing challenges in offering competitive, fair, and market-aligned compensation. Determining the appropriate salary for an employee or a candidate requires evaluating multiple factors simultaneously—such as age, gender, education, job role, and years of experience. Without a data-driven approach, salary benchmarking can be biased, inconsistent, or misaligned with the market, leading to either employee attrition (if underpaid) or unnecessary financial strain (if overpaid).

**Business Objective:**  
To build an interpretable **Multiple Linear Regression (MLR)** model capable of predicting the expected annual salary of an employee based on observable demographic and professional attributes. The objective is to quantify the association between individual characteristics (e.g., years of experience vs. education level) and compensation, enabling data-driven salary benchmarking and compensation planning.

**Stakeholders:**  
HR Teams, Recruiters, Hiring Managers, Compensation Analysts, and Job Seekers.

---

## 2. Dataset, Data Understanding & Source

**Dataset Selection:**  
For this project, we evaluated multiple public datasets and selected the **Salary Prediction Dataset** from Kaggle (published by rkiattisak) because it offers a mix of numerical and categorical variables ideal for regression analysis, while remaining clean enough for interpretable academic presentation.

- **Source:** Kaggle (Salary Prediction Dataset) / GitHub Mirrors
- **Shape:** 6,704 observations (raw) and 6 columns.
- **Target Variable:** `Salary` (Annual in USD)
- **Features (Predictors):**
  - `Age` (Numerical, Continuous) - Employee age in years.
  - `Gender` (Categorical, Nominal) - Male, Female, Other.
  - `Education Level` (Categorical, Ordinal) - High School, Bachelor's, Master's, PhD.
  - `Job Title` (Categorical, Nominal) - Specific professional role (e.g., Software Engineer, Data Scientist).
  - `Years of Experience` (Numerical, Continuous) - Total years working in the industry.

---

## 3. Exploratory Data Analysis (EDA)

The complete EDA involves 27 generated visualizations located in the `visualizations/` directory.

**Univariate Analysis:**
- **Salary:** Shows a right-skewed normal distribution centered around a median of ~$115,000.
- **Experience:** Spans from 0 to 34 years, with most employees falling in the 3–12 year range.
- **Education Level:** The majority of the workforce holds a Bachelor's or Master's degree.

**Bivariate Analysis:**
- **Experience vs. Salary:** Scatter plots reveal a very strong positive linear trend. As experience increases, salary generally rises at a consistent rate.
- **Education vs. Salary:** Boxplots show a distinct stepwise increase in median salaries moving from High School → Bachelor's → Master's → PhD.
- **Role vs. Salary:** Director and Senior Manager roles cluster at the top of the salary spectrum, while Junior Associates cluster at the bottom.

**Correlation Analysis:**
- The Pearson correlation matrix showed that `Years of Experience` has an extremely high correlation with `Salary` (r ≈ 0.92).
- `Age` is also highly correlated with `Salary` (r ≈ 0.89) but is strongly collinear with `Years of Experience` (r ≈ 0.95).

---

## 4. Data Preparation & Cleaning

A structured pipeline was implemented to handle data quality issues before modeling:

1. **Cleaning:**
   - **Missing Values:** Minimal (less than 0.1% across columns); handled by dropping the affected rows to avoid imputation bias.
   - **Duplicates:** Removed 4,912 exact duplicate rows. Retaining them would falsely inflate confidence and bias model variance.
   - **Label Inconsistencies:** Standardized overlapping categories (e.g., "Bachelor's" and "Bachelor's Degree" merged; "phD" and "PhD" merged).
   - **Outliers:** Implausible salary values (e.g., $350) were dropped as data entry errors. Legitimate high-end salaries (>$200K) for senior roles were retained as genuine data.
   - **Cleaned Dataset:** Concluded with a robust set of **1,782 distinct, high-quality records**.

2. **Train/Test Split:**
   - **Split:** 80% Training (1,425 samples), 20% Testing (357 samples).
   - **Rationale:** Simulates real-world conditions where the model is evaluated on unseen data to test generalizability.

3. **Preprocessing Pipeline (scikit-learn `ColumnTransformer`):**
   - **Numerical:** Handled with `SimpleImputer(median)` and `StandardScaler()`. Scaling ensures the magnitude of coefficients can be somewhat compared, though primary focus remains interpretation.
   - **Categorical:** Handled with `SimpleImputer(most_frequent)` and `OneHotEncoder(drop='first')`. Dropping the first category prevents the "dummy variable trap" (perfect multicollinearity).
   - *Crucially, all preprocessing was fitted exclusively on the training data to prevent data leakage.*

---

## 5. Choice of Algorithm

**Selected Algorithm: Multiple Linear Regression (MLR)**

**Why MLR?**
1. **Interpretability:** Unlike "black box" models (Random Forests, Neural Networks), MLR provides a precise mathematical formula. Stakeholders can see exactly how much an additional year of experience or a Master's degree is worth (the coefficients).
2. **Project Requirement:** Fits the algorithmic constraint for the end-term assignment.
3. **Suitability for the Data:** EDA demonstrated strong linear relationships (e.g., Experience vs. Salary), making a linear model mathematically appropriate.

*(An optional phase compared MLR to Ridge, Lasso, and non-linear models. MLR remained highly competitive, validating the choice.)*

---

## 6. Model Building & Interpretation

We fit the model using both `sklearn.linear_model.LinearRegression` (for prediction pipelines) and `statsmodels.api.OLS` (for deep statistical inference).

**Equation Form:**
`Salary = β0 + β1(Age) + β2(Experience) + β3(Gender_Male) + ... + βn(Job_Title)`

**Coefficient Interpretation (Business View):**
- **Intercept (β0):** Represents the baseline predicted salary when all variables are at their reference point.
- **Positive Coefficients:** Variables like `Years of Experience` hold large positive coefficients. Holding other factors constant, an increase in experience results in a calculated increase in predicted salary.
- **Categorical Coefficients:** A positive coefficient for "PhD" (relative to the dropped reference class "Bachelor's Degree") indicates the premium the market places on a doctorate. 

*(Actual coefficient values can be seen by executing `python main.py` or reviewing `reports/FINAL_RESULTS.md`.)*

---

## 7. Model Evaluation & Diagnostics

**Evaluation Metrics (Test Set):**
- **Mean Absolute Error (MAE):** ~$17,683. On average, predictions are off by this amount.
- **Root Mean Squared Error (RMSE):** ~$23,432. Shows penalization for larger prediction errors.
- **R-squared (R²):** ~0.7916. The model explains roughly 80% of the variance in salary.
- **Cross-Validation:** 5-Fold CV confirmed consistent R² (~0.81) across different folds, indicating robustness and a lack of severe overfitting.
- **Baseline Comparison:** A DummyRegressor (predicting the mean) yielded a test MAE of ~$44,348. Our model reduced error by ~60%.

**Regression Diagnostics & Assumptions:**
- **Linearity:** Met (Residual plot showed random scatter).
- **Normality of Residuals:** Partially met. Shapiro-Wilk rejected strict normality, but given a large N, the Central Limit Theorem allows coefficient estimates to remain valid.
- **Multicollinearity (VIF):** `Age` and `Experience` showed high VIFs (~9.3). This is logically expected. Both were retained because they possess distinct business meanings, and multicollinearity does not bias prediction estimates.
- **Homoscedasticity:** Breusch-Pagan test detected heteroscedasticity, meaning prediction variance increases at higher salary levels.

---

## 8. Business Insights & Recommendations

1. **Experience is the Ultimate Driver:** The correlation and coefficient magnitude confirm that professional tenure is the single largest determinant of salary.
2. **The Education Premium:** Advanced degrees consistently shift the salary baseline upward. Companies should use this data to standardise degree-based compensations.
3. **Role Defines the Ceiling:** Certain job titles act as multipliers. Transitioning into "Director" or "Principal" roles generates significant salary leaps independent of age.
4. **Recommendation for HR:** Utilize the model's predictions as a "benchmark estimate" when structuring job offers, ensuring they align with market standards to attract and retain talent.

---

## 9. New Concept / Innovation

**Salary What-If Simulator with Prediction Intervals (PI)**
Instead of just outputting a single number (point estimate), we engineered a simulation module that wraps the regression logic. 
- **What it does:** Allows HR to tweak a hypothetical employee's profile (e.g., adding 5 years of experience or upgrading a degree) and instantly see the simulated salary change.
- **The Innovation (Prediction Intervals):** We calculate a 95% Prediction Interval for individual predictions using standard errors and leverage points. This communicates *uncertainty* (e.g., "Expected Salary: $120k, 95% Interval: $85k - $155k"), which is far more actionable for risk-averse business decision-makers than a simple point estimate.
- **Interactive App:** We packaged this into an interactive `app.py` using Streamlit.

---

## 10. Limitations & Conclusion

**Limitations:**
1. **Feature Constraint:** We lacked vital variables such as Industry (Tech vs Retail), Location (San Francisco vs Ohio), or Company Size, which easily account for the remaining 20% unexplained variance.
2. **Heteroscedasticity:** As salaries increase, prediction errors increase. The model struggles more to predict executive pay than junior pay.
3. **Correlation ≠ Causation:** We measure association. Getting a Master's degree does not mathematically guarantee a salary bump; it is just associated with one.

**Conclusion:**
We successfully deployed an end-to-end Multiple Linear Regression pipeline that predicts employee salaries with ~80% accuracy (R²). The project proves that transparent, interpretable models can deliver highly accurate business insights. By augmenting the model with a What-If Simulator and Prediction Intervals, we bridged the gap between academic statistics and applied business intelligence.

---

## 11. References
1. Dataset: Kaggle Salary Prediction Dataset by rkiattisak
2. Python Libraries: Scikit-learn, Pandas, NumPy, Statsmodels, Matplotlib, Seaborn, Streamlit.
3. James, G., Witten, D., Hastie, T., & Tibshirani, R. (2013). *An Introduction to Statistical Learning*. Springer.
4. Montgomery, D.C., Peck, E.A., & Vining, G.G. (2012). *Introduction to Linear Regression Analysis*. Wiley.
