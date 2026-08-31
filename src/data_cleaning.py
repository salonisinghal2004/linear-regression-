"""
data_cleaning.py — Data cleaning, validation, and preprocessing.
============================================================
Phase 4: Data Cleaning

This module handles:
  1. Fixing education-level inconsistencies
  2. Handling missing values
  3. Removing true duplicate rows
  4. Validating ages, experience, salary
  5. Investigating and handling outliers (Phase 6)
  6. Feature engineering (Phase 7)
  7. Documenting every cleaning decision
"""

import pandas as pd
import numpy as np

from src.utils import (
    TARGET, NUMERICAL_FEATURES, CATEGORICAL_FEATURES,
    get_raw_path, get_cleaned_path, ensure_dirs,
    print_section, print_subsection,
)


def clean_dataset(df):
    """
    Perform complete data cleaning on the raw dataset.

    Every decision is documented with a print statement explaining WHY.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset.

    Returns
    -------
    pd.DataFrame
        Cleaned dataset.
    dict
        Cleaning summary with before/after counts and decisions.
    """
    print_section("DATA CLEANING (Phase 4)")

    decisions = []
    rows_before = len(df)
    cols_before = df.shape[1]
    df = df.copy()

    print(f"Before cleaning: {rows_before} rows × {cols_before} columns\n")

    # ──────────────────────────────────────────────────────
    # 1. Strip whitespace from string columns
    # ──────────────────────────────────────────────────────
    print_subsection("1. Strip Whitespace from String Columns")
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip()
        # Convert 'nan' strings back to actual NaN
        df[col] = df[col].replace("nan", np.nan)
    decisions.append("Stripped leading/trailing whitespace from all text columns "
                     "to prevent duplicate categories due to spacing.")
    print("✓ Stripped whitespace from:", list(str_cols))

    # ──────────────────────────────────────────────────────
    # 2. Fix Education Level inconsistencies
    # ──────────────────────────────────────────────────────
    print_subsection("2. Fix Education Level Inconsistencies")
    print("Before fix:")
    print(df["Education Level"].value_counts().to_string())

    education_mapping = {
        "Bachelor's": "Bachelor's Degree",
        "Master's": "Master's Degree",
        "phD": "PhD",
    }
    df["Education Level"] = df["Education Level"].replace(education_mapping)
    decisions.append(
        "Standardized education labels: 'Bachelor\\'s' → 'Bachelor\\'s Degree', "
        "'Master\\'s' → 'Master\\'s Degree', 'phD' → 'PhD'. "
        "WHY: These are clearly the same categories with inconsistent labeling."
    )
    print("\nAfter fix:")
    print(df["Education Level"].value_counts().to_string())

    # ──────────────────────────────────────────────────────
    # 3. Handle case inconsistencies in Gender
    # ──────────────────────────────────────────────────────
    print_subsection("3. Validate Gender Values")
    print("Gender values:", df["Gender"].value_counts().to_string())
    # Title-case for consistency
    df["Gender"] = df["Gender"].str.title()
    decisions.append("Title-cased Gender column for consistency.")

    # ──────────────────────────────────────────────────────
    # 4. Handle missing values
    # ──────────────────────────────────────────────────────
    print_subsection("4. Handle Missing Values")
    missing = df.isnull().sum()
    print(f"Missing values per column:\n{missing[missing > 0].to_string()}")
    total_missing_rows = df.isnull().any(axis=1).sum()
    print(f"\nTotal rows with any missing value: {total_missing_rows}")

    # Since missing values are very few (2-5 per column), drop those rows
    df_before_drop = len(df)
    df = df.dropna()
    rows_dropped_missing = df_before_drop - len(df)
    decisions.append(
        f"Dropped {rows_dropped_missing} rows with missing values. "
        f"WHY: Only {rows_dropped_missing} rows (~{rows_dropped_missing/df_before_drop*100:.2f}% "
        f"of data) had missing values. Imputation is unnecessary for such a small fraction, "
        f"and dropping avoids introducing artificial patterns."
    )
    print(f"✓ Dropped {rows_dropped_missing} rows with missing values")

    # ──────────────────────────────────────────────────────
    # 5. Handle duplicate rows
    # ──────────────────────────────────────────────────────
    print_subsection("5. Handle Duplicate Rows")
    n_dup = df.duplicated().sum()
    print(f"Exact duplicate rows found: {n_dup}")

    # Investigate: are duplicates real or artifacts?
    # In a salary dataset, many employees can share identical characteristics
    # (same age, role, education, experience) and similar salary.
    # However, having ~73% duplicates suggests this is a generated dataset
    # where combinations were repeated.
    # Decision: Remove exact duplicates but keep first occurrence.
    df_before_dedup = len(df)
    df = df.drop_duplicates(keep="first")
    rows_dropped_dup = df_before_dedup - len(df)
    decisions.append(
        f"Removed {rows_dropped_dup} exact duplicate rows (kept first occurrence). "
        f"WHY: While employees can share characteristics, exact row duplicates "
        f"(identical across ALL columns) are redundant and inflate the dataset. "
        f"Retaining them would give disproportionate weight to repeated observations."
    )
    print(f"✓ Removed {rows_dropped_dup} duplicates, {len(df)} rows remain")

    # ──────────────────────────────────────────────────────
    # 6. Validate Age values
    # ──────────────────────────────────────────────────────
    print_subsection("6. Validate Age")
    print(f"Age range: {df['Age'].min():.0f} – {df['Age'].max():.0f}")
    invalid_age = df[(df["Age"] < 18) | (df["Age"] > 75)]
    print(f"Ages outside 18–75 range: {len(invalid_age)} rows")
    if len(invalid_age) > 0:
        df = df[(df["Age"] >= 18) & (df["Age"] <= 75)]
        decisions.append(
            f"Removed {len(invalid_age)} rows with implausible age values "
            f"(outside 18-75 range). WHY: Employment age is typically 18-75."
        )
    else:
        decisions.append("All ages are within the plausible range (18-75). No rows removed.")

    # ──────────────────────────────────────────────────────
    # 7. Validate Experience values
    # ──────────────────────────────────────────────────────
    print_subsection("7. Validate Years of Experience")
    print(f"Experience range: {df['Years of Experience'].min():.0f} – "
          f"{df['Years of Experience'].max():.0f}")

    # Check experience > (age - 16) — one can start working at ~16
    impossible_exp = df[df["Years of Experience"] > (df["Age"] - 16)]
    print(f"Rows where experience > (age - 16): {len(impossible_exp)}")
    if len(impossible_exp) > 0:
        print("  These may reflect early starters. Retaining unless extreme.")
        # Only remove truly impossible: experience > age
        truly_impossible = df[df["Years of Experience"] > df["Age"]]
        if len(truly_impossible) > 0:
            df = df[df["Years of Experience"] <= df["Age"]]
            decisions.append(
                f"Removed {len(truly_impossible)} rows where experience exceeds age. "
                f"WHY: Physically impossible."
            )
        else:
            decisions.append("No rows have experience exceeding age. No removal needed.")
    else:
        decisions.append("All experience values are plausible relative to age.")

    # Negative experience check
    neg_exp = df[df["Years of Experience"] < 0]
    if len(neg_exp) > 0:
        df = df[df["Years of Experience"] >= 0]
        decisions.append(f"Removed {len(neg_exp)} rows with negative experience.")
    else:
        decisions.append("No negative experience values found.")

    # ──────────────────────────────────────────────────────
    # 8. Validate Salary values
    # ──────────────────────────────────────────────────────
    print_subsection("8. Validate Salary")
    print(f"Salary range: ${df['Salary'].min():,.0f} – ${df['Salary'].max():,.0f}")

    # Check for negative/zero salary
    neg_salary = df[df["Salary"] <= 0]
    print(f"Salary <= 0: {len(neg_salary)} rows")
    if len(neg_salary) > 0:
        df = df[df["Salary"] > 0]
        decisions.append(f"Removed {len(neg_salary)} rows with non-positive salary.")

    # Check for suspiciously low salary (< $10,000 annual)
    low_salary = df[df["Salary"] < 10000]
    print(f"Salary < $10,000 (annual): {len(low_salary)} rows")
    if len(low_salary) > 0:
        print("  These are suspiciously low for annual salary in USD:")
        print(low_salary.to_string())
        # Remove as likely data errors (e.g., $350 annual is not plausible)
        df = df[df["Salary"] >= 10000]
        decisions.append(
            f"Removed {len(low_salary)} rows with salary < $10,000. "
            f"WHY: For annual USD salary, values like $350 are implausible "
            f"and likely represent data entry errors or monthly/hourly rates "
            f"mixed with annual values."
        )
    else:
        decisions.append("All salary values appear plausible for annual USD compensation.")

    # ──────────────────────────────────────────────────────
    # 9. Fix Job Title inconsistencies
    # ──────────────────────────────────────────────────────
    print_subsection("9. Job Title Consistency Check")
    # Title-case job titles for consistency
    df["Job Title"] = df["Job Title"].str.strip().str.title()
    n_titles = df["Job Title"].nunique()
    print(f"Unique job titles after standardization: {n_titles}")
    decisions.append(f"Title-cased all job titles for consistency. {n_titles} unique titles remain.")

    # ──────────────────────────────────────────────────────
    # 10. Reset index
    # ──────────────────────────────────────────────────────
    df = df.reset_index(drop=True)

    # ──────────────────────────────────────────────────────
    # Summary
    # ──────────────────────────────────────────────────────
    rows_after = len(df)
    cols_after = df.shape[1]
    total_removed = rows_before - rows_after

    print_subsection("CLEANING SUMMARY")
    print(f"Before: {rows_before} rows × {cols_before} columns")
    print(f"After:  {rows_after} rows × {cols_after} columns")
    print(f"Total rows removed: {total_removed} ({total_removed/rows_before*100:.1f}%)")
    print(f"\nDecisions made:")
    for i, d in enumerate(decisions, 1):
        print(f"  {i}. {d}")

    summary = {
        "rows_before": rows_before,
        "cols_before": cols_before,
        "rows_after": rows_after,
        "cols_after": cols_after,
        "rows_removed": total_removed,
        "rows_dropped_missing": rows_dropped_missing,
        "rows_dropped_duplicates": rows_dropped_dup,
        "decisions": decisions,
    }
    return df, summary


def analyze_outliers(df):
    """
    Phase 6: Investigate outliers using IQR and Z-score methods.

    Does NOT automatically delete outliers. Each outlier is categorized as:
      A. Data error
      B. Genuine high-salary employee
      C. Unusual but valid observation

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset.

    Returns
    -------
    dict
        Outlier analysis results.
    """
    print_section("OUTLIER ANALYSIS (Phase 6)")

    results = {}

    for col in ["Salary", "Age", "Years of Experience"]:
        print_subsection(f"Outlier Analysis: {col}")
        values = df[col]

        # IQR method
        Q1 = values.quantile(0.25)
        Q3 = values.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers_iqr = df[(values < lower_bound) | (values > upper_bound)]

        print(f"  Q1 = {Q1:,.2f}, Q3 = {Q3:,.2f}, IQR = {IQR:,.2f}")
        print(f"  Lower bound = {lower_bound:,.2f}")
        print(f"  Upper bound = {upper_bound:,.2f}")
        print(f"  Outliers (IQR): {len(outliers_iqr)} ({len(outliers_iqr)/len(df)*100:.1f}%)")

        # Z-score method
        z_scores = np.abs((values - values.mean()) / values.std())
        outliers_z = df[z_scores > 3]
        print(f"  Outliers (|Z| > 3): {len(outliers_z)}")

        # Classification
        if col == "Salary":
            print(f"\n  Classification of {col} outliers:")
            if len(outliers_iqr) > 0:
                high_outliers = outliers_iqr[outliers_iqr[col] > upper_bound]
                low_outliers = outliers_iqr[outliers_iqr[col] < lower_bound]
                print(f"    High-salary outliers: {len(high_outliers)}")
                print(f"    Low-salary outliers:  {len(low_outliers)}")
                print(f"    → High-salary outliers are likely GENUINE senior employees (Category B)")
                print(f"    → Low-salary outliers were already removed in cleaning (Category A)")
            print(f"  DECISION: Retain salary outliers. Removing genuine high earners would")
            print(f"  bias the model against senior/executive salary predictions.")

        results[col] = {
            "Q1": float(Q1), "Q3": float(Q3), "IQR": float(IQR),
            "lower_bound": float(lower_bound), "upper_bound": float(upper_bound),
            "n_outliers_iqr": len(outliers_iqr),
            "n_outliers_zscore": len(outliers_z),
        }

    return results


def engineer_features(df):
    """
    Phase 7: Feature Engineering.

    Creates new features where theoretically justified.
    Each feature is documented with rationale.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset.

    Returns
    -------
    pd.DataFrame
        Dataset with engineered features.
    list
        Feature engineering decisions.
    """
    print_section("FEATURE ENGINEERING (Phase 7)")

    df = df.copy()
    fe_decisions = []

    # ──────────────────────────────────────────────────────
    # 1. Experience buckets
    # ──────────────────────────────────────────────────────
    print_subsection("1. Experience Buckets")
    bins = [0, 2, 5, 10, 15, 20, float("inf")]
    labels = ["0-2 yrs", "3-5 yrs", "6-10 yrs", "11-15 yrs", "16-20 yrs", "20+ yrs"]
    df["Experience_Bucket"] = pd.cut(
        df["Years of Experience"], bins=bins, labels=labels, right=True
    )
    print("Created Experience_Bucket for exploratory analysis (not used in model).")
    print(df["Experience_Bucket"].value_counts().sort_index().to_string())
    fe_decisions.append(
        "Created Experience_Bucket (0-2, 3-5, 6-10, 11-15, 16-20, 20+ years). "
        "WHY: Useful for EDA to visualize salary trends across career stages. "
        "NOT used as a model predictor (original continuous variable is more informative "
        "and avoids information loss)."
    )

    # ──────────────────────────────────────────────────────
    # 2. Job Title Grouping
    # ──────────────────────────────────────────────────────
    print_subsection("2. Job Title Grouping")
    # Many job titles appear rarely. Group rare titles into "Other"
    # to reduce dimensionality for one-hot encoding.
    title_counts = df["Job Title"].value_counts()
    min_count = 30  # Keep titles with at least 30 occurrences
    frequent_titles = title_counts[title_counts >= min_count].index.tolist()
    n_original = df["Job Title"].nunique()
    df["Job_Title_Grouped"] = df["Job Title"].where(
        df["Job Title"].isin(frequent_titles), other="Other"
    )
    n_grouped = df["Job_Title_Grouped"].nunique()
    print(f"Original job titles: {n_original}")
    print(f"Titles with >= {min_count} occurrences: {len(frequent_titles)}")
    print(f"After grouping: {n_grouped} categories (including 'Other')")
    print(df["Job_Title_Grouped"].value_counts().to_string())
    fe_decisions.append(
        f"Grouped rare job titles (< {min_count} occurrences) into 'Other'. "
        f"Reduced from {n_original} to {n_grouped} categories. "
        f"WHY: One-hot encoding {n_original} titles would create excessive columns, "
        f"increase multicollinearity, and overfit to rare titles. "
        f"Does NOT create leakage (grouping is based on frequency, not salary)."
    )

    # ──────────────────────────────────────────────────────
    # 3. Education Ordinal Encoding (for analysis only)
    # ──────────────────────────────────────────────────────
    print_subsection("3. Education Ordinal Mapping (for analysis)")
    edu_order = {
        "High School": 1,
        "Bachelor's Degree": 2,
        "Master's Degree": 3,
        "PhD": 4,
    }
    df["Education_Ordinal"] = df["Education Level"].map(edu_order)
    print("Education ordinal mapping (for correlation analysis):")
    for k, v in edu_order.items():
        print(f"  {k} → {v}")
    fe_decisions.append(
        "Created Education_Ordinal mapping (High School=1, Bachelor's=2, Master's=3, PhD=4). "
        "WHY: Education has a natural ordinal relationship. This numeric encoding "
        "allows inclusion in correlation analysis. For the regression model, "
        "One-Hot Encoding is used instead to avoid imposing equal spacing assumptions."
    )

    # ──────────────────────────────────────────────────────
    # 4. Log Salary (for analysis of normality)
    # ──────────────────────────────────────────────────────
    print_subsection("4. Log Salary Transformation Check")
    from scipy import stats
    salary_skew = df["Salary"].skew()
    log_salary = np.log1p(df["Salary"])
    log_skew = log_salary.skew()
    print(f"Salary skewness:       {salary_skew:.4f}")
    print(f"Log(Salary) skewness:  {log_skew:.4f}")

    if abs(log_skew) < abs(salary_skew) and abs(salary_skew) > 0.5:
        print("→ Log transformation reduces skewness. Will evaluate both models.")
        df["Log_Salary"] = log_salary
        fe_decisions.append(
            f"Created Log_Salary (log1p transform). Original skewness={salary_skew:.4f}, "
            f"log skewness={log_skew:.4f}. WHY: If salary is right-skewed, log transform "
            f"can improve linear regression assumptions. Model will be compared with/without."
        )
    else:
        print("→ Salary is approximately symmetric. Log transform not beneficial.")
        df["Log_Salary"] = log_salary  # Still compute for comparison
        fe_decisions.append(
            f"Salary skewness is {salary_skew:.4f} — approximately symmetric. "
            f"Log transform computed for comparison but not strictly needed."
        )

    # ──────────────────────────────────────────────────────
    # 5. Document what was NOT created
    # ──────────────────────────────────────────────────────
    print_subsection("5. Features NOT Created (and why)")
    print("• No salary-derived predictors → would create target leakage")
    print("• No Age × Experience interaction → these are highly correlated,")
    print("  adding interaction would worsen multicollinearity")
    print("• No Gender × Role interaction → not theoretically justified,")
    print("  would increase dimensionality without clear benefit")
    fe_decisions.append(
        "Deliberately did NOT create salary-derived features (leakage), "
        "Age×Experience interaction (high correlation → multicollinearity), "
        "or Gender×Role interaction (not theoretically justified)."
    )

    print_subsection("Feature Engineering Summary")
    for i, d in enumerate(fe_decisions, 1):
        print(f"  {i}. {d}")

    return df, fe_decisions


def save_cleaned_data(df):
    """Save the cleaned dataset to the processed directory."""
    ensure_dirs()
    path = get_cleaned_path()
    df.to_csv(path, index=False)
    print(f"\n✓ Cleaned dataset saved to: {path}")
    print(f"  Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    return path


# ──────────────────────────────────────────────────────────
# Standalone execution
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data_collection import load_dataset
    df = load_dataset()
    df_clean, cleaning_summary = clean_dataset(df)
    outlier_results = analyze_outliers(df_clean)
    df_final, fe_decisions = engineer_features(df_clean)
    save_cleaned_data(df_final)
