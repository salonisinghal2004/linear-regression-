"""
data_collection.py — Dataset download, loading, and initial inspection.
============================================================
Phase 2: Dataset Verification

This module handles:
  1. Downloading the dataset from its public source
  2. Loading it into a pandas DataFrame
  3. Performing initial inspection (shape, dtypes, missing values, etc.)
  4. Creating a dataset documentation table
"""

import os
import urllib.request
import pandas as pd
import numpy as np

from src.utils import (
    DATASET_URL, RAW_FILENAME, DATA_RAW_DIR,
    TARGET, NUMERICAL_FEATURES, CATEGORICAL_FEATURES,
    SALARY_CURRENCY, SALARY_PERIOD,
    ensure_dirs, get_raw_path, print_section, print_subsection,
)


def download_dataset(force=False):
    """
    Download the Salary Prediction dataset from GitHub mirror.

    Parameters
    ----------
    force : bool
        If True, re-download even if the file already exists.

    Returns
    -------
    str
        Path to the downloaded file.
    """
    ensure_dirs()
    filepath = get_raw_path()

    if os.path.exists(filepath) and not force:
        print(f"Dataset already exists at: {filepath}")
        return filepath

    print(f"Downloading dataset from:\n  {DATASET_URL}")
    response = urllib.request.urlopen(DATASET_URL)
    data = response.read()
    with open(filepath, "wb") as f:
        f.write(data)
    print(f"Downloaded {len(data):,} bytes → {filepath}")
    return filepath


def load_dataset(filepath=None):
    """
    Load the raw CSV dataset into a pandas DataFrame.

    Parameters
    ----------
    filepath : str, optional
        Path to CSV file.  Defaults to the standard raw data path.

    Returns
    -------
    pd.DataFrame
    """
    if filepath is None:
        filepath = get_raw_path()
    # Handle BOM (byte-order mark) that may be present
    df = pd.read_csv(filepath, encoding="utf-8-sig")
    print(f"Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def inspect_dataset(df):
    """
    Perform comprehensive initial inspection of the dataset.

    Prints:
    - Shape, columns, dtypes
    - Sample records (head + tail)
    - Missing values per column
    - Duplicate row count
    - Descriptive statistics
    - Unique values for categorical columns
    - Salary range and currency info

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    dict
        Summary statistics dictionary for use in reports.
    """
    print_section("DATASET INSPECTION (Phase 2)")

    # --- Basic shape ---
    print_subsection("Shape & Columns")
    print(f"Rows:    {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
    print(f"\nColumn details:")
    for col in df.columns:
        print(f"  • {col:25s}  dtype={str(df[col].dtype):10s}  "
              f"non-null={df[col].notna().sum()}")

    # --- Sample records ---
    print_subsection("First 5 Records")
    print(df.head().to_string())
    print_subsection("Last 5 Records")
    print(df.tail().to_string())

    # --- Missing values ---
    print_subsection("Missing Values")
    missing = df.isnull().sum()
    missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
    missing_df = pd.DataFrame({
        "Missing Count": missing,
        "Missing %": missing_pct
    })
    print(missing_df.to_string())

    # --- Duplicates ---
    print_subsection("Duplicate Rows")
    n_dup = df.duplicated().sum()
    print(f"Exact duplicate rows: {n_dup} ({n_dup / len(df) * 100:.1f}%)")

    # --- Descriptive statistics ---
    print_subsection("Descriptive Statistics (Numerical)")
    print(df.describe().to_string())

    # --- Categorical unique values ---
    print_subsection("Categorical Variables — Unique Values")
    cat_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in cat_cols:
        nunique = df[col].nunique()
        print(f"\n{col} — {nunique} unique values:")
        if nunique <= 20:
            print(df[col].value_counts().to_string())
        else:
            print(f"  (showing top 15 of {nunique})")
            print(df[col].value_counts().head(15).to_string())

    # --- Salary details ---
    print_subsection("Target Variable: Salary")
    salary = df[TARGET].dropna()
    print(f"Currency: {SALARY_CURRENCY}")
    print(f"Period:   {SALARY_PERIOD}")
    print(f"Min:      ${salary.min():,.0f}")
    print(f"Max:      ${salary.max():,.0f}")
    print(f"Mean:     ${salary.mean():,.2f}")
    print(f"Median:   ${salary.median():,.2f}")
    print(f"Std Dev:  ${salary.std():,.2f}")

    # --- Build summary dict ---
    summary = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing_total": int(missing.sum()),
        "duplicates": n_dup,
        "salary_min": float(salary.min()),
        "salary_max": float(salary.max()),
        "salary_mean": float(salary.mean()),
        "salary_median": float(salary.median()),
        "n_job_titles": int(df["Job Title"].nunique()) if "Job Title" in df.columns else 0,
        "n_education_levels": int(df["Education Level"].nunique()) if "Education Level" in df.columns else 0,
    }
    return summary


def create_dataset_documentation(df):
    """
    Create a formatted dataset documentation table.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Documentation table with Feature, Data Type, Meaning, Missing %, Role.
    """
    print_subsection("Dataset Documentation Table")

    # Define roles and meanings
    feature_info = {
        "Age": ("Numerical", "Employee age in years", "Predictor"),
        "Gender": ("Categorical (Nominal)", "Employee gender", "Predictor"),
        "Education Level": ("Categorical (Ordinal)", "Highest education attained", "Predictor"),
        "Job Title": ("Categorical (Nominal)", "Current job role/position", "Predictor"),
        "Years of Experience": ("Numerical", "Total professional experience in years", "Predictor"),
        "Salary": ("Numerical (Continuous)", "Annual salary in USD", "Target"),
    }

    rows = []
    for col in df.columns:
        dtype, meaning, role = feature_info.get(
            col, ("Unknown", "Unknown", "Unknown")
        )
        missing_pct = df[col].isnull().sum() / len(df) * 100
        rows.append({
            "Feature": col,
            "Data Type": dtype,
            "Meaning": meaning,
            "Missing %": f"{missing_pct:.2f}%",
            "Role": role,
        })

    doc_df = pd.DataFrame(rows)
    print(doc_df.to_string(index=False))

    # --- Potential issues ---
    print("\n⚠ Potential Leakage Columns: None identified")
    print("⚠ Identifier Columns: None (no employee ID)")
    print(f"⚠ Salary currency: {SALARY_CURRENCY} (Annual)")
    print("⚠ No silent currency conversion performed")

    return doc_df


# ──────────────────────────────────────────────────────────
# Standalone execution
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    path = download_dataset()
    df = load_dataset(path)
    summary = inspect_dataset(df)
    doc = create_dataset_documentation(df)
