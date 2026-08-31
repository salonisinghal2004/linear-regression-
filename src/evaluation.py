"""
evaluation.py — Model evaluation, cross-validation, and train vs test analysis.
============================================================
Phase 15: Model Evaluation (MAE, RMSE, R², MAPE)
Phase 16: Cross-Validation
Phase 17: Train vs Test Analysis
"""

import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score

from src.utils import (
    CV_FOLDS, RANDOM_STATE,
    print_section, print_subsection,
)


def compute_metrics(y_true, y_pred, dataset_name=""):
    """
    Compute regression evaluation metrics.

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like
    dataset_name : str

    Returns
    -------
    dict
        MAE, RMSE, R², MAPE.
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    # MAPE — only if no zero values in y_true
    if np.all(y_true != 0):
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    else:
        mape = np.nan

    return {"MAE": mae, "RMSE": rmse, "R²": r2, "MAPE": mape}


def evaluate_models(baseline, lr_model, X_train, X_test, y_train, y_test):
    """
    Phase 15: Evaluate baseline and Linear Regression on train/test.

    Parameters
    ----------
    baseline : DummyRegressor
    lr_model : LinearRegression
    X_train, X_test : np.ndarray
    y_train, y_test : pd.Series

    Returns
    -------
    pd.DataFrame
        Evaluation results table.
    dict
        All metric values.
    """
    print_section("MODEL EVALUATION (Phase 15)")

    results = []

    # Baseline predictions
    baseline_train_pred = np.full(len(y_train), y_train.mean())
    baseline_test_pred = np.full(len(y_test), y_train.mean())

    # LR predictions
    lr_train_pred = lr_model.predict(X_train)
    lr_test_pred = lr_model.predict(X_test)

    # Compute metrics
    for model_name, train_pred, test_pred in [
        ("Dummy Baseline", baseline_train_pred, baseline_test_pred),
        ("Linear Regression", lr_train_pred, lr_test_pred),
    ]:
        train_metrics = compute_metrics(y_train, train_pred, "Train")
        test_metrics = compute_metrics(y_test, test_pred, "Test")

        results.append({
            "Model": model_name,
            "Dataset": "Train",
            **{f"{k}": v for k, v in train_metrics.items()}
        })
        results.append({
            "Model": model_name,
            "Dataset": "Test",
            **{f"{k}": v for k, v in test_metrics.items()}
        })

    results_df = pd.DataFrame(results)

    # Format for display
    display_df = results_df.copy()
    display_df["MAE"] = display_df["MAE"].apply(lambda x: f"${x:,.2f}")
    display_df["RMSE"] = display_df["RMSE"].apply(lambda x: f"${x:,.2f}")
    display_df["R²"] = display_df["R²"].apply(lambda x: f"{x:.4f}")
    display_df["MAPE"] = display_df["MAPE"].apply(
        lambda x: f"{x:.2f}%" if not np.isnan(x) else "N/A"
    )

    print(display_df.to_string(index=False))

    # Metric explanations
    print_subsection("Metric Explanations")
    print("MAE  (Mean Absolute Error):")
    print("  → Average absolute prediction error in USD.")
    print("  → Easy to interpret: 'On average, predictions are off by $X.'")
    print()
    print("RMSE (Root Mean Squared Error):")
    print("  → Penalizes larger errors more heavily than MAE.")
    print("  → More sensitive to outliers and extreme mispredictions.")
    print()
    print("R²   (R-squared / Coefficient of Determination):")
    print("  → Proportion of salary variance explained by the model.")
    print("  → R²=1.0 means perfect prediction, R²=0 means no better than the mean.")
    print()
    print("MAPE (Mean Absolute Percentage Error):")
    print("  → Average percentage error relative to actual salary.")
    print("  → Useful when salary magnitudes vary widely.")

    # Improvement over baseline
    print_subsection("Improvement Over Baseline")
    baseline_test_mae = results_df[
        (results_df["Model"] == "Dummy Baseline") &
        (results_df["Dataset"] == "Test")
    ]["MAE"].values[0]
    lr_test_mae = results_df[
        (results_df["Model"] == "Linear Regression") &
        (results_df["Dataset"] == "Test")
    ]["MAE"].values[0]

    improvement = (baseline_test_mae - lr_test_mae) / baseline_test_mae * 100
    print(f"  Baseline Test MAE: ${baseline_test_mae:,.2f}")
    print(f"  LR Test MAE:       ${lr_test_mae:,.2f}")
    print(f"  Improvement:       {improvement:.1f}% reduction in MAE")
    print(f"  → Linear Regression {'BEATS' if improvement > 0 else 'does NOT beat'} "
          f"the baseline, proving it provides {'genuine' if improvement > 0 else 'no'} "
          f"predictive value.")

    return results_df, {
        "baseline_test_mae": baseline_test_mae,
        "lr_test_mae": lr_test_mae,
        "lr_train_pred": lr_train_pred,
        "lr_test_pred": lr_test_pred,
    }


def cross_validate(model, X_train, y_train, cv=CV_FOLDS):
    """
    Phase 16: K-Fold Cross-Validation.

    Parameters
    ----------
    model : estimator
    X_train : np.ndarray
    y_train : pd.Series
    cv : int

    Returns
    -------
    dict
        Cross-validation results.
    """
    print_section("CROSS-VALIDATION (Phase 16)")

    print(f"Method: {cv}-Fold Cross-Validation")
    print(f"WHY: A single train/test split can give optimistic or pessimistic")
    print(f"results depending on which data ends up in each set.")
    print(f"Cross-validation provides a more robust performance estimate by")
    print(f"averaging results across {cv} different splits.\n")

    # Compute CV scores for multiple metrics
    scoring = {
        "neg_mae": "neg_mean_absolute_error",
        "neg_rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    cv_results = {}
    for name, scorer in scoring.items():
        scores = cross_val_score(
            model, X_train, y_train, cv=cv, scoring=scorer
        )
        if "neg_" in name:
            scores = -scores  # Convert negative scores back to positive
            clean_name = name.replace("neg_", "").upper()
        else:
            clean_name = name.upper()
        cv_results[clean_name] = {
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "scores": scores.tolist(),
        }

    # Display results
    cv_table = []
    for metric, vals in cv_results.items():
        cv_table.append({
            "Metric": metric,
            "Mean": f"{vals['mean']:,.2f}" if metric != "R2" else f"{vals['mean']:.4f}",
            "Std Dev": f"{vals['std']:,.2f}" if metric != "R2" else f"{vals['std']:.4f}",
            "Individual Folds": ", ".join(
                [f"{v:,.0f}" if metric != "R2" else f"{v:.4f}" for v in vals['scores']]
            ),
        })

    cv_df = pd.DataFrame(cv_table)
    print(cv_df.to_string(index=False))

    print_subsection("Cross-Validation Interpretation")
    r2_mean = cv_results["R2"]["mean"]
    r2_std = cv_results["R2"]["std"]
    print(f"Mean R² = {r2_mean:.4f} ± {r2_std:.4f}")
    if r2_std < 0.05:
        print("→ Low standard deviation — model performance is consistent across folds.")
    else:
        print("→ Higher standard deviation — model performance varies across folds,")
        print("  possibly due to data variability or small dataset size.")

    return cv_results


def analyze_train_test_gap(eval_results_df):
    """
    Phase 17: Train vs Test performance analysis.

    Parameters
    ----------
    eval_results_df : pd.DataFrame
        Evaluation results from evaluate_models().

    Returns
    -------
    dict
        Overfitting/underfitting analysis.
    """
    print_section("TRAIN VS TEST ANALYSIS (Phase 17)")

    lr_results = eval_results_df[eval_results_df["Model"] == "Linear Regression"]
    train_r2 = lr_results[lr_results["Dataset"] == "Train"]["R²"].values[0]
    test_r2 = lr_results[lr_results["Dataset"] == "Test"]["R²"].values[0]
    train_mae = lr_results[lr_results["Dataset"] == "Train"]["MAE"].values[0]
    test_mae = lr_results[lr_results["Dataset"] == "Test"]["MAE"].values[0]

    r2_gap = train_r2 - test_r2
    mae_gap_pct = (test_mae - train_mae) / train_mae * 100

    print(f"Train R²: {train_r2:.4f}")
    print(f"Test R²:  {test_r2:.4f}")
    print(f"R² gap:   {r2_gap:.4f}")
    print(f"\nTrain MAE: ${train_mae:,.2f}")
    print(f"Test MAE:  ${test_mae:,.2f}")
    print(f"MAE increase: {mae_gap_pct:.1f}%")

    analysis = {
        "train_r2": train_r2,
        "test_r2": test_r2,
        "r2_gap": r2_gap,
        "train_mae": train_mae,
        "test_mae": test_mae,
    }

    print_subsection("Diagnosis")
    if r2_gap < 0.02:
        print("✓ Minimal train-test gap → NO overfitting detected.")
        print("  The model generalizes well to unseen data.")
        analysis["diagnosis"] = "Good generalization — no overfitting"
    elif r2_gap < 0.05:
        print("⚠ Small train-test gap → Slight overfitting, but acceptable.")
        print("  The model's training performance is slightly optimistic.")
        analysis["diagnosis"] = "Slight overfitting — acceptable"
    elif r2_gap < 0.10:
        print("⚠ Moderate train-test gap → Some overfitting.")
        print("  Consider regularization (Ridge/Lasso) or reducing features.")
        analysis["diagnosis"] = "Moderate overfitting"
    else:
        print("⚠ Large train-test gap → Significant overfitting!")
        print("  The model memorizes training data but fails on new data.")
        analysis["diagnosis"] = "Significant overfitting"

    if test_r2 < 0.3:
        print("\n⚠ Test R² is low — the model has limited predictive power.")
        print("  This may indicate that the available features don't fully")
        print("  capture salary variation, or that the relationship is non-linear.")
        analysis["note"] = "Limited predictive power"

    return analysis
