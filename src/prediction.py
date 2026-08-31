"""
prediction.py — Prediction system, What-If Simulator, and prediction intervals.
============================================================
Phase 21: Innovation — Salary What-If Simulator + Prediction Uncertainty
Phase 22: Optional AUC Extension
Phase 23: Prediction System (predict_salary function)
"""

import pandas as pd
import numpy as np
import joblib
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report,
)

from src.utils import (
    TARGET, RANDOM_STATE, SALARY_CURRENCY,
    get_model_path, get_viz_path, ensure_dirs,
    print_section, print_subsection,
)
from src.eda import setup_style, save_fig


def save_model_and_pipeline(model, preprocessor, feature_names):
    """
    Save the trained model and preprocessing pipeline using joblib.

    Parameters
    ----------
    model : LinearRegression
    preprocessor : ColumnTransformer
    feature_names : list
    """
    ensure_dirs()
    model_path = get_model_path("linear_regression_model.joblib")
    pipeline_path = get_model_path("preprocessing_pipeline.joblib")
    features_path = get_model_path("feature_names.joblib")

    joblib.dump(model, model_path)
    joblib.dump(preprocessor, pipeline_path)
    joblib.dump(feature_names, features_path)

    print(f"✓ Model saved:       {model_path}")
    print(f"✓ Pipeline saved:    {pipeline_path}")
    print(f"✓ Feature names saved: {features_path}")
    return model_path, pipeline_path


def load_model_and_pipeline():
    """Load saved model and preprocessing pipeline."""
    model = joblib.load(get_model_path("linear_regression_model.joblib"))
    preprocessor = joblib.load(get_model_path("preprocessing_pipeline.joblib"))
    feature_names = joblib.load(get_model_path("feature_names.joblib"))
    return model, preprocessor, feature_names


def predict_salary(age, experience, gender, education_level, job_title,
                   model=None, preprocessor=None):
    """
    Phase 23: Reusable salary prediction function.

    Parameters
    ----------
    age : float
    experience : float
    gender : str
    education_level : str
    job_title : str
    model : LinearRegression, optional
    preprocessor : ColumnTransformer, optional

    Returns
    -------
    dict
        Predicted salary and input summary.
    """
    if model is None or preprocessor is None:
        model, preprocessor, _ = load_model_and_pipeline()

    # Validate inputs
    if age < 18 or age > 75:
        raise ValueError(f"Age must be between 18 and 75, got {age}")
    if experience < 0:
        raise ValueError(f"Experience must be non-negative, got {experience}")
    if experience > age - 16:
        print(f"⚠ Warning: {experience} years of experience seems high for age {age}")

    # Determine which job title column the preprocessor expects
    from src.preprocessing import get_feature_columns
    # Build input DataFrame matching the training structure
    input_data = pd.DataFrame([{
        "Age": age,
        "Years of Experience": experience,
        "Gender": gender,
        "Education Level": education_level,
        "Job_Title_Grouped": job_title,
    }])

    # Check if preprocessor expects Job_Title_Grouped or Job Title
    expected_features = preprocessor.feature_names_in_
    if "Job_Title_Grouped" not in expected_features and "Job Title" in expected_features:
        input_data = input_data.rename(columns={"Job_Title_Grouped": "Job Title"})

    # Apply preprocessing and predict
    try:
        X_processed = preprocessor.transform(input_data)
        predicted_salary = model.predict(X_processed)[0]
    except Exception as e:
        raise ValueError(f"Prediction failed: {e}. Check that input values match "
                        f"training categories.")

    result = {
        "predicted_salary": float(predicted_salary),
        "currency": SALARY_CURRENCY,
        "inputs": {
            "age": age,
            "experience": experience,
            "gender": gender,
            "education_level": education_level,
            "job_title": job_title,
        }
    }

    return result


def compute_prediction_interval(model, X_train, y_train, X_new, confidence=0.95):
    """
    Compute prediction interval for a new observation.

    Uses the standard formula for prediction intervals in OLS:
    ŷ ± t_{α/2, n-p-1} × s × √(1 + x₀ᵀ(XᵀX)⁻¹x₀)

    Parameters
    ----------
    model : LinearRegression
    X_train : np.ndarray
    y_train : pd.Series
    X_new : np.ndarray
    confidence : float

    Returns
    -------
    tuple
        (lower_bound, upper_bound, prediction)
    """
    from scipy import stats

    n = X_train.shape[0]
    p = X_train.shape[1]

    # Predictions
    y_pred_train = model.predict(X_train)
    prediction = model.predict(X_new)[0]

    # Residual standard error
    residuals = y_train.values - y_pred_train
    s2 = np.sum(residuals**2) / (n - p - 1)
    s = np.sqrt(s2)

    # Leverage of new point: x₀ᵀ(XᵀX)⁻¹x₀
    try:
        XtX_inv = np.linalg.inv(X_train.T @ X_train)
        leverage = float(X_new @ XtX_inv @ X_new.T)
    except np.linalg.LinAlgError:
        # Fallback: use pseudo-inverse
        XtX_inv = np.linalg.pinv(X_train.T @ X_train)
        leverage = float(X_new @ XtX_inv @ X_new.T)

    # Prediction standard error
    se_pred = s * np.sqrt(1 + leverage)

    # t-critical value
    alpha = 1 - confidence
    t_crit = stats.t.ppf(1 - alpha / 2, df=n - p - 1)

    lower = prediction - t_crit * se_pred
    upper = prediction + t_crit * se_pred

    return float(lower), float(upper), float(prediction)


def what_if_simulator(model, preprocessor, X_train, y_train, df):
    """
    Phase 21: Salary What-If Simulator.

    Creates scenarios showing how changing employee characteristics
    affects the predicted salary.

    Parameters
    ----------
    model : LinearRegression
    preprocessor : ColumnTransformer
    X_train : np.ndarray
    y_train : pd.Series
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        What-if scenario results.
    """
    print_section("SALARY WHAT-IF SIMULATOR (Phase 21 — Innovation)")

    print("The What-If Simulator allows users to change employee characteristics")
    print("and observe how the predicted salary changes. This provides an")
    print("INTERPRETABLE and INTERACTIVE way to understand the model.\n")

    # Get common values from data for realistic scenarios
    common_roles = df["Job_Title_Grouped"].value_counts().head(5).index.tolist() \
        if "Job_Title_Grouped" in df.columns else df["Job Title"].value_counts().head(5).index.tolist()
    education_levels = ["High School", "Bachelor's Degree", "Master's Degree", "PhD"]

    # Define scenarios
    scenarios = [
        {"name": "Scenario A: Junior Software Engineer",
         "age": 25, "experience": 3, "gender": "Male",
         "education": "Bachelor's Degree",
         "role": common_roles[0] if common_roles else "Software Engineer"},
        {"name": "Scenario B: Same person, 5 more years experience",
         "age": 30, "experience": 8, "gender": "Male",
         "education": "Bachelor's Degree",
         "role": common_roles[0] if common_roles else "Software Engineer"},
        {"name": "Scenario C: Same experience, Master's degree",
         "age": 30, "experience": 8, "gender": "Male",
         "education": "Master's Degree",
         "role": common_roles[0] if common_roles else "Software Engineer"},
        {"name": "Scenario D: Senior Data Scientist",
         "age": 40, "experience": 15, "gender": "Female",
         "education": "PhD",
         "role": common_roles[1] if len(common_roles) > 1 else "Data Scientist"},
        {"name": "Scenario E: Entry-level, High School",
         "age": 22, "experience": 1, "gender": "Female",
         "education": "High School",
         "role": common_roles[-1] if common_roles else "Sales Associate"},
    ]

    results = []
    for scenario in scenarios:
        try:
            pred = predict_salary(
                age=scenario["age"],
                experience=scenario["experience"],
                gender=scenario["gender"],
                education_level=scenario["education"],
                job_title=scenario["role"],
                model=model,
                preprocessor=preprocessor,
            )

            # Compute prediction interval
            input_df = pd.DataFrame([{
                "Age": scenario["age"],
                "Years of Experience": scenario["experience"],
                "Gender": scenario["gender"],
                "Education Level": scenario["education"],
                "Job_Title_Grouped": scenario["role"],
            }])
            # Check column name
            if "Job_Title_Grouped" not in preprocessor.feature_names_in_:
                if "Job Title" in preprocessor.feature_names_in_:
                    input_df = input_df.rename(columns={"Job_Title_Grouped": "Job Title"})

            X_new = preprocessor.transform(input_df)
            lower, upper, _ = compute_prediction_interval(
                model, X_train, y_train, X_new
            )

            results.append({
                "Scenario": scenario["name"],
                "Age": scenario["age"],
                "Experience": scenario["experience"],
                "Education": scenario["education"],
                "Role": scenario["role"],
                "Predicted Salary": f"${pred['predicted_salary']:,.0f}",
                "95% PI Lower": f"${max(0, lower):,.0f}",
                "95% PI Upper": f"${upper:,.0f}",
            })
        except Exception as e:
            results.append({
                "Scenario": scenario["name"],
                "Predicted Salary": f"Error: {e}",
            })

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))

    # Discussion
    print_subsection("What-If Analysis Discussion")
    print("Comparing Scenario A → B: Adding 5 years of experience")
    print("shows the model's estimate of how experience associates with salary.")
    print()
    print("Comparing Scenario B → C: Upgrading from Bachelor's to Master's")
    print("shows the model's estimate of education's association with salary.")
    print()
    print("⚠ IMPORTANT: These are MODEL ESTIMATES, not guaranteed salary values.")
    print("  The prediction interval shows the uncertainty around each estimate.")
    print("  A wider interval means less certainty in the prediction.")
    print()
    print("Prediction intervals assume:")
    print("  • Errors are normally distributed")
    print("  • The model structure is correct")
    print("  • The new observation comes from the same population as training data")

    # Visualization of what-if
    setup_style()
    fig, ax = plt.subplots(figsize=(12, 6))
    scenario_names = [r["Scenario"].split(": ")[1] if ": " in r["Scenario"]
                      else r["Scenario"] for r in results if "Error" not in str(r.get("Predicted Salary", ""))]
    predictions = [float(r["Predicted Salary"].replace("$", "").replace(",", ""))
                   for r in results if "Error" not in str(r.get("Predicted Salary", ""))]
    lowers = [float(r.get("95% PI Lower", "0").replace("$", "").replace(",", ""))
              for r in results if "Error" not in str(r.get("Predicted Salary", ""))]
    uppers = [float(r.get("95% PI Upper", "0").replace("$", "").replace(",", ""))
              for r in results if "Error" not in str(r.get("Predicted Salary", ""))]

    y_pos = range(len(scenario_names))
    ax.barh(y_pos, predictions, color="#2196F3", alpha=0.7, label="Predicted Salary")
    ax.errorbar(predictions, y_pos,
                xerr=[np.array(predictions) - np.array(lowers),
                      np.array(uppers) - np.array(predictions)],
                fmt="none", ecolor="red", capsize=5, label="95% Prediction Interval")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(scenario_names)
    ax.set_xlabel("Salary (USD)")
    ax.set_title("What-If Salary Scenarios with Prediction Intervals",
                 fontsize=14, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "22_what_if_analysis.png")

    return results_df


def optional_classification_extension(X_train, X_test, y_train, y_test):
    """
    Phase 22: Optional AUC Classification Extension.

    Converts salary into High/Low using median threshold,
    then builds a separate Logistic Regression classifier.

    This is SEPARATE from the main Linear Regression model.

    Parameters
    ----------
    X_train, X_test : np.ndarray
    y_train, y_test : pd.Series

    Returns
    -------
    dict
        Classification results.
    """
    print_section("OPTIONAL CLASSIFICATION EXTENSION (Phase 22)")
    print("⚠ This is a SEPARATE experiment, NOT part of the main regression model.")
    print("  ROC-AUC is a CLASSIFICATION metric and does NOT apply to regression.\n")

    # Convert salary to binary using median
    median_salary = y_train.median()
    y_train_binary = (y_train >= median_salary).astype(int)
    y_test_binary = (y_test >= median_salary).astype(int)

    print(f"Threshold: Median salary = ${median_salary:,.0f}")
    print(f"  High Salary (≥ median): 1")
    print(f"  Low Salary  (< median): 0")
    print(f"\nTrain: {y_train_binary.sum()} high, {len(y_train_binary) - y_train_binary.sum()} low")
    print(f"Test:  {y_test_binary.sum()} high, {len(y_test_binary) - y_test_binary.sum()} low")

    # Logistic Regression
    clf = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
    clf.fit(X_train, y_train_binary)

    # Predictions
    y_train_proba = clf.predict_proba(X_train)[:, 1]
    y_test_proba = clf.predict_proba(X_test)[:, 1]
    y_train_pred_cls = clf.predict(X_train)
    y_test_pred_cls = clf.predict(X_test)

    # Metrics
    results = {
        "threshold": float(median_salary),
        "train_auc": roc_auc_score(y_train_binary, y_train_proba),
        "test_auc": roc_auc_score(y_test_binary, y_test_proba),
        "train_accuracy": accuracy_score(y_train_binary, y_train_pred_cls),
        "test_accuracy": accuracy_score(y_test_binary, y_test_pred_cls),
        "test_precision": precision_score(y_test_binary, y_test_pred_cls),
        "test_recall": recall_score(y_test_binary, y_test_pred_cls),
        "test_f1": f1_score(y_test_binary, y_test_pred_cls),
    }

    print_subsection("Classification Results")
    print(f"Train ROC-AUC: {results['train_auc']:.4f}")
    print(f"Test ROC-AUC:  {results['test_auc']:.4f}")
    print(f"Test Accuracy: {results['test_accuracy']:.4f}")
    print(f"Test Precision: {results['test_precision']:.4f}")
    print(f"Test Recall:    {results['test_recall']:.4f}")
    print(f"Test F1-Score:  {results['test_f1']:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(y_test_binary, y_test_pred_cls)
    print_subsection("Confusion Matrix (Test)")
    print(f"              Predicted Low  Predicted High")
    print(f"Actual Low       {cm[0,0]:5d}         {cm[0,1]:5d}")
    print(f"Actual High      {cm[1,0]:5d}         {cm[1,1]:5d}")

    # Classification Report
    print_subsection("Classification Report (Test)")
    print(classification_report(y_test_binary, y_test_pred_cls,
                                 target_names=["Low Salary", "High Salary"]))

    # ROC Curve
    setup_style()
    fig, ax = plt.subplots(figsize=(8, 8))
    fpr, tpr, _ = roc_curve(y_test_binary, y_test_proba)
    ax.plot(fpr, tpr, color="#2196F3", linewidth=2,
            label=f"Logistic Regression (AUC = {results['test_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (AUC = 0.500)")
    ax.set_title("ROC Curve — Optional Classification Extension",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.set_aspect("equal")
    fig.tight_layout()
    save_fig(fig, "22b_roc_curve.png")

    # Confusion matrix heatmap
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Low Salary", "High Salary"],
                yticklabels=["Low Salary", "High Salary"], ax=ax)
    ax.set_title("Confusion Matrix — Test Set", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    save_fig(fig, "22c_confusion_matrix.png")

    print("\n⚠ REMINDER: This classification extension is OPTIONAL and SEPARATE.")
    print("  The main model is Linear Regression for salary prediction.")
    print("  Never mix AUC with the regression R² / RMSE metrics.")

    return results


def plot_coefficient_visualization(coef_df, feature_names):
    """
    Phase 19: Create a coefficient visualization.

    Parameters
    ----------
    coef_df : pd.DataFrame
        Coefficient table from regression.py
    feature_names : list
    """
    print_subsection("Coefficient Visualization (Phase 19)")

    setup_style()

    # Sort by absolute coefficient, show top 20
    top_coefs = coef_df.nlargest(20, "Abs_Coefficient")

    fig, ax = plt.subplots(figsize=(12, max(6, len(top_coefs) * 0.4)))
    colors = ["#4CAF50" if c > 0 else "#f44336" for c in top_coefs["Coefficient"]]
    ax.barh(range(len(top_coefs)), top_coefs["Coefficient"], color=colors)
    ax.set_yticks(range(len(top_coefs)))
    ax.set_yticklabels(top_coefs["Feature"], fontsize=9)
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.set_title("Top 20 Regression Coefficients (by magnitude)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Coefficient Value")
    ax.invert_yaxis()

    # Add value labels
    for i, (_, row) in enumerate(top_coefs.iterrows()):
        ax.text(row["Coefficient"], i,
                f' {row["Coefficient"]:,.0f}',
                va="center", fontsize=8)

    fig.tight_layout()
    save_fig(fig, "19_coefficient_plot.png")

    print("  ✓ Coefficient plot saved")
    print("  Green bars = positive association with salary")
    print("  Red bars = negative association with salary")
    print("  ⚠ For one-hot encoded variables, coefficients are relative to")
    print("    the dropped reference category (first alphabetically).")
