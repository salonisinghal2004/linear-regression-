"""
regression.py — Linear Regression model building and interpretation.
============================================================
Phase 10: Baseline (DummyRegressor)
Phase 11: Multiple Linear Regression (sklearn)
Phase 12: Statistical Regression (statsmodels OLS)
Phase 19: Coefficient Analysis
Phase 20: Optional Model Comparison
"""

import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import statsmodels.api as sm

from src.utils import (
    TARGET, RANDOM_STATE,
    print_section, print_subsection,
)


def build_baseline(y_train, y_test):
    """
    Phase 10: Build a baseline model using DummyRegressor.

    The baseline always predicts the mean salary. Any useful model
    must beat this baseline to prove it provides value.

    Parameters
    ----------
    y_train : pd.Series
    y_test : pd.Series

    Returns
    -------
    DummyRegressor
        Fitted baseline model.
    """
    print_section("BASELINE MODEL (Phase 10)")

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(np.zeros((len(y_train), 1)), y_train)

    print(f"Baseline strategy: Predict the mean salary")
    print(f"Mean salary (training): ${y_train.mean():,.2f}")
    print(f"\nWHY a baseline is needed:")
    print(f"  • If our Linear Regression can't beat 'always predict the average',")
    print(f"    it provides no useful predictive value.")
    print(f"  • The baseline sets the MINIMUM bar for model performance.")

    return baseline


def build_linear_regression(X_train, y_train, feature_names):
    """
    Phase 11: Build the primary Multiple Linear Regression model.

    Salary = β0 + β1·X1 + β2·X2 + ... + βn·Xn

    Parameters
    ----------
    X_train : np.ndarray
        Preprocessed training features.
    y_train : pd.Series
        Training target.
    feature_names : list
        Names of features after preprocessing.

    Returns
    -------
    LinearRegression
        Fitted model.
    pd.DataFrame
        Coefficient table.
    """
    print_section("MULTIPLE LINEAR REGRESSION (Phase 11)")

    model = LinearRegression()
    model.fit(X_train, y_train)

    print(f"Model: sklearn.linear_model.LinearRegression")
    print(f"Intercept (β0): {model.intercept_:,.2f}")
    print(f"Number of coefficients: {len(model.coef_)}")

    # Create coefficient table
    coef_df = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": model.coef_,
        "Abs_Coefficient": np.abs(model.coef_),
    }).sort_values("Abs_Coefficient", ascending=False)

    coef_df["Direction"] = coef_df["Coefficient"].apply(
        lambda x: "Positive (+)" if x > 0 else "Negative (−)"
    )

    print_subsection("Coefficient Table (sorted by magnitude)")
    print(coef_df[["Feature", "Coefficient", "Direction"]].to_string(index=False))

    # Interpretation
    print_subsection("Coefficient Interpretation")
    print(f"Intercept = ${model.intercept_:,.2f}")
    print(f"  → This is the predicted salary when all features are at their")
    print(f"    reference/mean values (after scaling/encoding).\n")

    top_positive = coef_df[coef_df["Coefficient"] > 0].head(5)
    top_negative = coef_df[coef_df["Coefficient"] < 0].head(5)

    print("Top positive associations:")
    for _, row in top_positive.iterrows():
        print(f"  • {row['Feature']}: +${row['Coefficient']:,.2f}")
    print("\nTop negative associations:")
    for _, row in top_negative.iterrows():
        print(f"  • {row['Feature']}: ${row['Coefficient']:,.2f}")

    print(f"\n⚠ IMPORTANT: Coefficients represent ASSOCIATIONS, not causal effects.")
    print(f"  A positive coefficient means the feature is associated with higher")
    print(f"  salary in this model, NOT that it causes higher salary.")
    print(f"\n⚠ For categorical variables (one-hot encoded):")
    print(f"  Coefficients are relative to the DROPPED reference category.")
    print(f"  (drop='first' in OneHotEncoder)")

    return model, coef_df


def build_ols_model(X_train, y_train, feature_names):
    """
    Phase 12: Build a statsmodels OLS model for statistical inference.

    Provides: coefficients, standard errors, t-statistics, p-values,
    confidence intervals, R², adjusted R², F-statistic.

    Parameters
    ----------
    X_train : np.ndarray
    y_train : pd.Series
    feature_names : list

    Returns
    -------
    statsmodels RegressionResults
        OLS model results.
    pd.DataFrame
        Statistical coefficient table with p-values.
    """
    print_section("STATISTICAL REGRESSION — OLS (Phase 12)")

    # Add constant for intercept
    X_with_const = sm.add_constant(X_train)

    # Fit OLS
    ols_model = sm.OLS(y_train.values, X_with_const).fit()

    # Print full summary
    print(ols_model.summary())

    # Create clean coefficient table
    names = ["Intercept"] + list(feature_names)
    ci = ols_model.conf_int()
    coef_table = pd.DataFrame({
        "Feature": names,
        "Coefficient": np.array(ols_model.params),
        "Std Error": np.array(ols_model.bse),
        "t-statistic": np.array(ols_model.tvalues),
        "p-value": np.array(ols_model.pvalues),
        "CI Lower (95%)": np.array(ci[:, 0]) if isinstance(ci, np.ndarray) else ci.iloc[:, 0].values,
        "CI Upper (95%)": np.array(ci[:, 1]) if isinstance(ci, np.ndarray) else ci.iloc[:, 1].values,
    })

    print_subsection("Clean Coefficient Table")
    print(coef_table.to_string(index=False))

    # Identify significant variables
    print_subsection("Statistical Significance (α = 0.05)")
    sig = coef_table[coef_table["p-value"] < 0.05]
    nonsig = coef_table[coef_table["p-value"] >= 0.05]

    print(f"Statistically significant features (p < 0.05): {len(sig) - 1}")
    if len(sig) > 0:
        for _, row in sig.iterrows():
            if row["Feature"] != "Intercept":
                stars = "***" if row["p-value"] < 0.001 else "**" if row["p-value"] < 0.01 else "*"
                print(f"  • {row['Feature']}: p={row['p-value']:.4f} {stars}")

    if len(nonsig) > 0:
        print(f"\nNOT significant (p ≥ 0.05): {len(nonsig)}")
        for _, row in nonsig.iterrows():
            print(f"  • {row['Feature']}: p={row['p-value']:.4f}")

    print(f"\nModel Statistics:")
    print(f"  R²:          {ols_model.rsquared:.4f}")
    print(f"  Adjusted R²: {ols_model.rsquared_adj:.4f}")
    print(f"  F-statistic: {ols_model.fvalue:.2f}")
    print(f"  Prob(F):     {ols_model.f_pvalue:.2e}")

    print(f"\n⚠ IMPORTANT: Statistical significance ≠ practical significance.")
    print(f"  A variable can be statistically significant but have a tiny coefficient,")
    print(f"  meaning its practical effect on salary is negligible.")

    return ols_model, coef_table


def compare_models(X_train, y_train, X_test, y_test, feature_names):
    """
    Phase 20: Optional comparison with Ridge, Lasso, RF, GBR.

    Linear Regression remains the MAIN model.

    Parameters
    ----------
    X_train, X_test : np.ndarray
    y_train, y_test : pd.Series
    feature_names : list

    Returns
    -------
    dict
        Model comparison results.
    """
    print_section("OPTIONAL MODEL COMPARISON (Phase 20)")

    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression (α=1.0)": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Lasso Regression (α=1.0)": Lasso(alpha=1.0, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100, random_state=RANDOM_STATE
        ),
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)

        results.append({
            "Model": name,
            "Train MAE": mean_absolute_error(y_train, y_pred_train),
            "Test MAE": mean_absolute_error(y_test, y_pred_test),
            "Train RMSE": np.sqrt(mean_squared_error(y_train, y_pred_train)),
            "Test RMSE": np.sqrt(mean_squared_error(y_test, y_pred_test)),
            "Train R²": r2_score(y_train, y_pred_train),
            "Test R²": r2_score(y_test, y_pred_test),
        })

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))

    # Analysis
    print_subsection("Comparison Analysis")
    best_test_r2 = results_df.loc[results_df["Test R²"].idxmax()]
    lr_test_r2 = results_df[results_df["Model"] == "Linear Regression"]["Test R²"].values[0]

    print(f"Best test R²: {best_test_r2['Model']} ({best_test_r2['Test R²']:.4f})")
    print(f"Linear Regression test R²: {lr_test_r2:.4f}")

    if best_test_r2["Model"] == "Linear Regression":
        print("→ Linear Regression is the best model! Excellent for interpretability.")
    else:
        gap = best_test_r2["Test R²"] - lr_test_r2
        print(f"→ Gap: {gap:.4f} ({gap/lr_test_r2*100:.1f}% relative improvement)")
        if gap < 0.05:
            print("→ Linear Regression is competitive. The small gap does not")
            print("  justify sacrificing interpretability for a 'black-box' model.")
        else:
            print("→ Non-linear models perform notably better, suggesting")
            print("  non-linear relationships in the data. However, Linear Regression")
            print("  remains the project's primary model for interpretability.")

    print(f"\n⚠ Linear Regression is the MAIN model for this project.")
    print(f"  This comparison is for educational value only.")

    return results_df
