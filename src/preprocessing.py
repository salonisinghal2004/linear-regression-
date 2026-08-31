"""
preprocessing.py — Scikit-learn preprocessing pipeline.
============================================================
Phase 8: Preprocessing & Data Leakage Prevention
Phase 9: Train/Test Split

This module builds a proper sklearn Pipeline with:
  - ColumnTransformer for numerical/categorical features
  - OneHotEncoder for nominal categorical variables
  - StandardScaler for numerical variables
  - Train/test split with proper data leakage prevention
"""

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src.utils import (
    TARGET, RANDOM_STATE, TEST_SIZE,
    print_section, print_subsection,
)


def get_feature_columns(df):
    """
    Determine which columns to use as features for modeling.

    Uses Job_Title_Grouped (if available) instead of raw Job Title
    to reduce dimensionality.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    tuple
        (numerical_features, categorical_features, all_features)
    """
    numerical = ["Age", "Years of Experience"]
    categorical = ["Gender", "Education Level"]

    # Use grouped job titles if available
    if "Job_Title_Grouped" in df.columns:
        categorical.append("Job_Title_Grouped")
    elif "Job Title" in df.columns:
        categorical.append("Job Title")

    all_features = numerical + categorical
    return numerical, categorical, all_features


def split_data(df, target=TARGET, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """
    Phase 9: Split data into training and testing sets.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset.
    target : str
        Target column name.
    test_size : float
        Proportion of data for testing.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test)
    """
    print_section("TRAIN/TEST SPLIT (Phase 9)")

    numerical, categorical, all_features = get_feature_columns(df)

    X = df[all_features].copy()
    y = df[target].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    print(f"Total samples:   {len(X)}")
    print(f"Training samples: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
    print(f"Testing samples:  {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")

    # Check target distribution in train vs test
    print_subsection("Target Distribution Check")
    print(f"  Train — Mean: ${y_train.mean():,.2f}, Std: ${y_train.std():,.2f}, "
          f"Median: ${y_train.median():,.2f}")
    print(f"  Test  — Mean: ${y_test.mean():,.2f}, Std: ${y_test.std():,.2f}, "
          f"Median: ${y_test.median():,.2f}")

    diff_pct = abs(y_train.mean() - y_test.mean()) / y_train.mean() * 100
    print(f"  Mean difference: {diff_pct:.2f}%")
    if diff_pct < 5:
        print("  ✓ Train and test distributions are similar — good split.")
    else:
        print("  ⚠ Notable difference — consider stratified splitting.")

    print(f"\n  WHY split is necessary:")
    print(f"  • Training set is used to learn patterns (fit the model).")
    print(f"  • Testing set simulates unseen data to evaluate generalization.")
    print(f"  • Without splitting, metrics would be over-optimistic (data leakage).")
    print(f"  • random_state={random_state} ensures reproducibility.")

    return X_train, X_test, y_train, y_test


def build_preprocessor(numerical_features, categorical_features):
    """
    Build a ColumnTransformer preprocessing pipeline.

    Rules enforced:
    - OneHotEncoder for nominal categorical variables (NOT arbitrary numerics)
    - StandardScaler for numerical variables
    - All fitted ONLY on training data

    Parameters
    ----------
    numerical_features : list
    categorical_features : list

    Returns
    -------
    ColumnTransformer
    """
    print_subsection("Building Preprocessing Pipeline")

    # Numerical pipeline: impute + scale
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Categorical pipeline: impute + one-hot encode
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            drop="first",          # Drop first category to avoid multicollinearity
            sparse_output=False,
            handle_unknown="ignore",  # Handle unseen categories at prediction time
        )),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",  # Drop any columns not listed
    )

    print(f"  Numerical features ({len(numerical_features)}): {numerical_features}")
    print(f"    → SimpleImputer(median) → StandardScaler")
    print(f"  Categorical features ({len(categorical_features)}): {categorical_features}")
    print(f"    → SimpleImputer(most_frequent) → OneHotEncoder(drop='first')")
    print(f"\n  WHY OneHotEncoder (not label encoding):")
    print(f"  • Gender and Job Title are NOMINAL — no inherent order")
    print(f"  • Assigning arbitrary numbers (Engineer=1, Manager=2) would imply")
    print(f"    an ordinal relationship that doesn't exist")
    print(f"  • drop='first' avoids the dummy variable trap (perfect multicollinearity)")
    print(f"\n  WHY StandardScaler:")
    print(f"  • Age and Years of Experience have different scales")
    print(f"  • Scaling makes coefficients comparable")
    print(f"  • Fitted ONLY on training data to prevent data leakage")

    return preprocessor


def fit_transform_pipeline(preprocessor, X_train, X_test):
    """
    Fit the preprocessor on training data and transform both sets.

    Critical: The preprocessor sees ONLY training data during fitting.

    Parameters
    ----------
    preprocessor : ColumnTransformer
    X_train : pd.DataFrame
    X_test : pd.DataFrame

    Returns
    -------
    tuple
        (X_train_processed, X_test_processed, feature_names)
    """
    print_subsection("Fitting & Transforming")

    # Fit on training data ONLY
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform test data using the already-fitted preprocessor
    X_test_processed = preprocessor.transform(X_test)

    # Get feature names
    feature_names = get_feature_names(preprocessor)

    print(f"  X_train shape: {X_train.shape} → {X_train_processed.shape}")
    print(f"  X_test  shape: {X_test.shape} → {X_test_processed.shape}")
    print(f"  Total features after encoding: {len(feature_names)}")
    print(f"\n  ✓ Preprocessor fitted ONLY on training data")
    print(f"  ✓ No test data information leaked into preprocessing")

    return X_train_processed, X_test_processed, feature_names


def get_feature_names(preprocessor):
    """
    Extract feature names from the fitted ColumnTransformer.

    Returns
    -------
    list
        Feature names after transformation.
    """
    feature_names = []

    # Numerical features (unchanged names)
    num_features = preprocessor.transformers_[0][2]
    feature_names.extend(num_features)

    # Categorical features (one-hot encoded names)
    try:
        encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
        cat_feature_names = encoder.get_feature_names_out(
            preprocessor.transformers_[1][2]
        )
        feature_names.extend(cat_feature_names)
    except Exception:
        # Fallback: generic names
        n_cat = preprocessor.transform(
            pd.DataFrame(columns=preprocessor.feature_names_in_)
        ).shape[1] - len(num_features)
        feature_names.extend([f"cat_{i}" for i in range(n_cat)])

    return feature_names


def run_preprocessing(df):
    """
    Execute the full preprocessing pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset with engineered features.

    Returns
    -------
    dict
        Contains X_train, X_test, y_train, y_test, preprocessor,
        X_train_processed, X_test_processed, feature_names.
    """
    print_section("PREPROCESSING (Phase 8)")

    numerical, categorical, all_features = get_feature_columns(df)
    X_train, X_test, y_train, y_test = split_data(df)
    preprocessor = build_preprocessor(numerical, categorical)
    X_train_proc, X_test_proc, feature_names = fit_transform_pipeline(
        preprocessor, X_train, X_test
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "X_train_processed": X_train_proc,
        "X_test_processed": X_test_proc,
        "feature_names": feature_names,
        "numerical_features": numerical,
        "categorical_features": categorical,
    }
