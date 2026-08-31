"""
main.py — Complete project pipeline orchestrator.
============================================================
Runs all 38 phases of the Employee Salary Prediction project
in the correct order, using actual data and generating actual
results. No fabricated metrics or graphs.

Usage:
    python main.py
"""

import sys
import os
import warnings

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.utils import (
    ensure_dirs, print_section, print_subsection, suppress_warnings,
    DATASET_SOURCE, DATASET_KAGGLE_URL, SALARY_CURRENCY, SALARY_PERIOD,
    RANDOM_STATE, TEST_SIZE, CV_FOLDS,
)

suppress_warnings()


def main():
    """Run the complete salary prediction pipeline."""

    print("=" * 70)
    print("  EMPLOYEE SALARY PREDICTION USING MULTIPLE LINEAR REGRESSION")
    print("  End-Term Group Project — Complete Analysis Pipeline")
    print("=" * 70)

    # ──────────────────────────────────────────────────────────
    # PHASE 1 — DATASET RESEARCH (completed in planning phase)
    # ──────────────────────────────────────────────────────────
    print_section("PHASE 1 — DATASET RESEARCH")
    print(f"Dataset selected: Salary Prediction Dataset")
    print(f"Source: {DATASET_SOURCE}")
    print(f"Kaggle URL: {DATASET_KAGGLE_URL}")
    print(f"Reason: 6,704 rows, 6 columns with Age, Gender, Education Level,")
    print(f"        Job Title, Years of Experience, Salary. Suitable for")
    print(f"        Multiple Linear Regression with mixed feature types.")

    # ──────────────────────────────────────────────────────────
    # PHASE 2 — DATASET VERIFICATION
    # ──────────────────────────────────────────────────────────
    from src.data_collection import download_dataset, load_dataset, inspect_dataset, create_dataset_documentation

    filepath = download_dataset()
    df_raw = load_dataset(filepath)
    dataset_summary = inspect_dataset(df_raw)
    doc_table = create_dataset_documentation(df_raw)

    # ──────────────────────────────────────────────────────────
    # PHASE 3 — BUSINESS PROBLEM
    # ──────────────────────────────────────────────────────────
    print_section("BUSINESS PROBLEM (Phase 3)")
    print("""
BUSINESS PROBLEM:
  Companies and HR teams need reliable salary benchmarks to understand
  how employee characteristics such as experience, job role, and education
  are associated with compensation.

BUSINESS OBJECTIVE:
  Build an interpretable Multiple Linear Regression model that estimates
  expected salary from employee career and education characteristics.

RESEARCH QUESTIONS:
  1. How strongly is experience associated with salary?
  2. Does job role have a significant relationship with salary?
  3. Does education level correspond to salary differences?
  4. Which variables are most strongly associated with salary?
  5. How accurately can Linear Regression predict salary?
  6. Does a more interpretable linear model provide useful salary estimates?

STAKEHOLDERS:
  • HR teams — salary benchmarking and compensation planning
  • Recruiters — making competitive salary offers
  • Employees — understanding salary expectations
  • Compensation analysts — market analysis

EXPECTED BUSINESS VALUE:
  • Data-driven salary estimates for hiring decisions
  • Understanding which factors drive salary variation
  • Transparent, interpretable model (unlike black-box approaches)

NOTE: The model estimates 'predicted salary' — it does NOT determine
the 'correct' salary for an individual. Correlation ≠ causation.
""")

    # ──────────────────────────────────────────────────────────
    # PHASE 4 — DATA CLEANING
    # ──────────────────────────────────────────────────────────
    from src.data_cleaning import clean_dataset, analyze_outliers, engineer_features, save_cleaned_data

    df_clean, cleaning_summary = clean_dataset(df_raw)

    # ──────────────────────────────────────────────────────────
    # PHASE 6 — OUTLIER ANALYSIS
    # ──────────────────────────────────────────────────────────
    outlier_results = analyze_outliers(df_clean)

    # ──────────────────────────────────────────────────────────
    # PHASE 7 — FEATURE ENGINEERING
    # ──────────────────────────────────────────────────────────
    df_final, fe_decisions = engineer_features(df_clean)
    save_cleaned_data(df_final)

    # ──────────────────────────────────────────────────────────
    # PHASE 5 — EDA
    # ──────────────────────────────────────────────────────────
    from src.eda import run_eda
    eda_results = run_eda(df_final)

    # ──────────────────────────────────────────────────────────
    # PHASES 8–9 — PREPROCESSING & TRAIN/TEST SPLIT
    # ──────────────────────────────────────────────────────────
    from src.preprocessing import run_preprocessing
    prep_data = run_preprocessing(df_final)

    X_train = prep_data["X_train"]
    X_test = prep_data["X_test"]
    y_train = prep_data["y_train"]
    y_test = prep_data["y_test"]
    preprocessor = prep_data["preprocessor"]
    X_train_proc = prep_data["X_train_processed"]
    X_test_proc = prep_data["X_test_processed"]
    feature_names = prep_data["feature_names"]
    numerical_features = prep_data["numerical_features"]
    categorical_features = prep_data["categorical_features"]

    # ──────────────────────────────────────────────────────────
    # PHASE 10 — BASELINE
    # ──────────────────────────────────────────────────────────
    from src.regression import build_baseline, build_linear_regression, build_ols_model, compare_models

    baseline = build_baseline(y_train, y_test)

    # ──────────────────────────────────────────────────────────
    # PHASE 11 — LINEAR REGRESSION
    # ──────────────────────────────────────────────────────────
    lr_model, coef_df = build_linear_regression(X_train_proc, y_train, feature_names)

    # ──────────────────────────────────────────────────────────
    # PHASE 12 — STATISTICAL REGRESSION (OLS)
    # ──────────────────────────────────────────────────────────
    ols_model, ols_coef_table = build_ols_model(X_train_proc, y_train, feature_names)

    # ──────────────────────────────────────────────────────────
    # PHASE 13 — VIF ANALYSIS
    # ──────────────────────────────────────────────────────────
    from src.diagnostics import calculate_vif, check_assumptions, plot_test_actual_vs_predicted

    vif_df = calculate_vif(X_train_proc, feature_names, numerical_features)

    # ──────────────────────────────────────────────────────────
    # PHASE 14 — REGRESSION ASSUMPTIONS
    # ──────────────────────────────────────────────────────────
    assumption_results = check_assumptions(
        lr_model, X_train_proc, y_train, feature_names, ols_model
    )

    # ──────────────────────────────────────────────────────────
    # PHASE 15 — MODEL EVALUATION
    # ──────────────────────────────────────────────────────────
    from src.evaluation import evaluate_models, cross_validate, analyze_train_test_gap

    eval_results_df, eval_extras = evaluate_models(
        baseline, lr_model, X_train_proc, X_test_proc, y_train, y_test
    )

    # ──────────────────────────────────────────────────────────
    # PHASE 16 — CROSS-VALIDATION
    # ──────────────────────────────────────────────────────────
    from sklearn.linear_model import LinearRegression
    cv_model = LinearRegression()
    cv_results = cross_validate(cv_model, X_train_proc, y_train)

    # ──────────────────────────────────────────────────────────
    # PHASE 17 — TRAIN VS TEST ANALYSIS
    # ──────────────────────────────────────────────────────────
    gap_analysis = analyze_train_test_gap(eval_results_df)

    # ──────────────────────────────────────────────────────────
    # PHASE 18 — TEST SET ACTUAL VS PREDICTED
    # ──────────────────────────────────────────────────────────
    plot_test_actual_vs_predicted(lr_model, X_test_proc, y_test)

    # ──────────────────────────────────────────────────────────
    # PHASE 19 — COEFFICIENT ANALYSIS
    # ──────────────────────────────────────────────────────────
    from src.prediction import plot_coefficient_visualization
    plot_coefficient_visualization(coef_df, feature_names)

    # ──────────────────────────────────────────────────────────
    # PHASE 20 — OPTIONAL MODEL COMPARISON
    # ──────────────────────────────────────────────────────────
    comparison_df = compare_models(X_train_proc, y_train, X_test_proc, y_test, feature_names)

    # ──────────────────────────────────────────────────────────
    # PHASE 21 — INNOVATION: WHAT-IF SIMULATOR
    # ──────────────────────────────────────────────────────────
    from src.prediction import what_if_simulator, save_model_and_pipeline

    what_if_results = what_if_simulator(
        lr_model, preprocessor, X_train_proc, y_train, df_final
    )

    # ──────────────────────────────────────────────────────────
    # PHASE 22 — OPTIONAL CLASSIFICATION EXTENSION
    # ──────────────────────────────────────────────────────────
    from src.prediction import optional_classification_extension
    cls_results = optional_classification_extension(
        X_train_proc, X_test_proc, y_train, y_test
    )

    # ──────────────────────────────────────────────────────────
    # PHASE 23 — SAVE MODEL & PREDICTION SYSTEM
    # ──────────────────────────────────────────────────────────
    print_section("PREDICTION SYSTEM (Phase 23)")
    save_model_and_pipeline(lr_model, preprocessor, feature_names)

    # Test prediction function
    print_subsection("Testing predict_salary function")
    from src.prediction import predict_salary, load_model_and_pipeline
    test_pred = predict_salary(
        age=30, experience=5, gender="Male",
        education_level="Bachelor's Degree",
        job_title="Software Engineer",
        model=lr_model, preprocessor=preprocessor,
    )
    print(f"  Test prediction: ${test_pred['predicted_salary']:,.2f}")

    # Test reload
    print_subsection("Testing model reload")
    loaded_model, loaded_pipeline, loaded_names = load_model_and_pipeline()
    reload_pred = predict_salary(
        age=30, experience=5, gender="Male",
        education_level="Bachelor's Degree",
        job_title="Software Engineer",
        model=loaded_model, preprocessor=loaded_pipeline,
    )
    print(f"  Reloaded prediction: ${reload_pred['predicted_salary']:,.2f}")
    assert abs(test_pred["predicted_salary"] - reload_pred["predicted_salary"]) < 0.01, \
        "Model reload prediction mismatch!"
    print("  ✓ Saved model produces identical predictions")

    # ──────────────────────────────────────────────────────────
    # COLLECT ALL RESULTS FOR REPORTS
    # ──────────────────────────────────────────────────────────
    all_results = {
        "dataset_summary": dataset_summary,
        "cleaning_summary": cleaning_summary,
        "outlier_results": outlier_results,
        "fe_decisions": fe_decisions,
        "eda_results": eda_results,
        "feature_names": feature_names,
        "eval_results_df": eval_results_df,
        "cv_results": cv_results,
        "gap_analysis": gap_analysis,
        "vif_df": vif_df,
        "coef_df": coef_df,
        "ols_coef_table": ols_coef_table,
        "assumption_results": assumption_results,
        "what_if_results": what_if_results,
        "cls_results": cls_results,
        "comparison_df": comparison_df,
        "lr_model": lr_model,
        "ols_model": ols_model,
    }

    # ──────────────────────────────────────────────────────────
    # GENERATE REPORTS
    # ──────────────────────────────────────────────────────────
    generate_final_results(all_results)

    print_section("PIPELINE COMPLETE")
    print("All phases executed successfully with ACTUAL data and results.")
    print(f"\nKey files generated:")
    print(f"  • data/raw/Salary_Data.csv — Raw dataset")
    print(f"  • data/processed/cleaned_salary_data.csv — Cleaned dataset")
    print(f"  • models/ — Saved model and pipeline")
    print(f"  • visualizations/ — All plots (PNG)")
    print(f"  • reports/ — Project reports, viva prep, cheat sheet")
    print(f"\nTo launch the interactive app:")
    print(f"  streamlit run app.py")

    return all_results


def generate_final_results(results):
    """Generate the FINAL_RESULTS.md report with actual metrics."""
    print_section("GENERATING FINAL RESULTS REPORT (Phase 37)")

    eval_df = results["eval_results_df"]
    cv = results["cv_results"]
    gap = results["gap_analysis"]
    vif = results["vif_df"]
    assumptions = results["assumption_results"]
    cleaning = results["cleaning_summary"]
    cls = results["cls_results"]

    # Extract metrics
    def get_metric(model, dataset, metric):
        row = eval_df[(eval_df["Model"] == model) & (eval_df["Dataset"] == dataset)]
        return row[metric].values[0] if len(row) > 0 else "N/A"

    # Build report content
    report = f"""# FINAL RESULTS — Employee Salary Prediction

## Dataset
- **Source:** {DATASET_SOURCE}
- **Original Rows:** {cleaning['rows_before']}
- **Rows After Cleaning:** {cleaning['rows_after']}
- **Columns:** 6 (Age, Gender, Education Level, Job Title, Years of Experience, Salary)
- **Target Variable:** Salary (Annual, {SALARY_CURRENCY})
- **Rows Removed:** {cleaning['rows_removed']} ({cleaning['rows_removed']/cleaning['rows_before']*100:.1f}%)

## Train/Test Split
- **Training:** {int(cleaning['rows_after'] * (1 - TEST_SIZE))} samples (~{(1-TEST_SIZE)*100:.0f}%)
- **Testing:** {int(cleaning['rows_after'] * TEST_SIZE)} samples (~{TEST_SIZE*100:.0f}%)
- **random_state:** {RANDOM_STATE}

## Baseline (DummyRegressor — mean)
| Dataset | MAE | RMSE | R² |
|---------|-----|------|-----|
| Train | ${get_metric('Dummy Baseline', 'Train', 'MAE'):,.2f} | ${get_metric('Dummy Baseline', 'Train', 'RMSE'):,.2f} | {get_metric('Dummy Baseline', 'Train', 'R²'):.4f} |
| Test | ${get_metric('Dummy Baseline', 'Test', 'MAE'):,.2f} | ${get_metric('Dummy Baseline', 'Test', 'RMSE'):,.2f} | {get_metric('Dummy Baseline', 'Test', 'R²'):.4f} |

## Linear Regression
| Dataset | MAE | RMSE | R² | MAPE |
|---------|-----|------|-----|------|
| Train | ${get_metric('Linear Regression', 'Train', 'MAE'):,.2f} | ${get_metric('Linear Regression', 'Train', 'RMSE'):,.2f} | {get_metric('Linear Regression', 'Train', 'R²'):.4f} | {get_metric('Linear Regression', 'Train', 'MAPE'):.2f}% |
| Test | ${get_metric('Linear Regression', 'Test', 'MAE'):,.2f} | ${get_metric('Linear Regression', 'Test', 'RMSE'):,.2f} | {get_metric('Linear Regression', 'Test', 'R²'):.4f} | {get_metric('Linear Regression', 'Test', 'MAPE'):.2f}% |

## Cross-Validation ({CV_FOLDS}-Fold)
| Metric | Mean | Std Dev |
|--------|------|---------|
| MAE | ${cv['MAE']['mean']:,.2f} | ${cv['MAE']['std']:,.2f} |
| RMSE | ${cv['RMSE']['mean']:,.2f} | ${cv['RMSE']['std']:,.2f} |
| R² | {cv['R2']['mean']:.4f} | {cv['R2']['std']:.4f} |

## Train vs Test Diagnosis
- **Train R²:** {gap['train_r2']:.4f}
- **Test R²:** {gap['test_r2']:.4f}
- **Gap:** {gap['r2_gap']:.4f}
- **Diagnosis:** {gap['diagnosis']}

## VIF Analysis
"""
    # Add VIF data
    num_vif = vif[vif["Type"] == "Numerical"]
    for _, row in num_vif.iterrows():
        report += f"- **{row['Feature']}:** VIF = {row['VIF']:.2f} — {row['Interpretation']}\n"

    report += f"""
## Regression Assumptions
| Assumption | Result |
|-----------|--------|
| Linearity | {assumptions.get('linearity', {}).get('conclusion', 'N/A')} |
| Independence | {assumptions.get('independence', {}).get('conclusion', 'N/A')} |
| Homoscedasticity | {assumptions.get('homoscedasticity', {}).get('conclusion', 'N/A')} |
| Normality | {assumptions.get('normality', {}).get('conclusion', 'N/A')} |

## Innovation
- **What-If Salary Simulator** with prediction intervals implemented
- Users can change employee characteristics and observe predicted salary changes
- 95% prediction intervals provide uncertainty quantification

## Optional AUC Extension
- **Performed:** Yes
- **Test ROC-AUC:** {cls['test_auc']:.4f}
- **Test Accuracy:** {cls['test_accuracy']:.4f}
- **Threshold:** Median salary = ${cls['threshold']:,.0f}

---
*Generated from actual model execution. No fabricated metrics.*
"""

    # Save report
    from src.utils import REPORTS_DIR
    os.makedirs(REPORTS_DIR, exist_ok=True)
    report_path = os.path.join(REPORTS_DIR, "FINAL_RESULTS.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"✓ Final results saved: {report_path}")


# ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    all_results = main()
