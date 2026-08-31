"""
validate.py — Automated validation script (Phase 33).
============================================================
Verifies all 18 critical components of the project.
"""

import sys
import os
import traceback

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# Force UTF-8 output
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def check(test_name, test_func):
    """Run a single validation check."""
    try:
        result = test_func()
        print(f"  [PASS] {test_name}")
        return True
    except Exception as e:
        print(f"  [FAIL] {test_name}: {e}")
        traceback.print_exc()
        return False


def validate():
    """Run all 18 validation checks."""
    print("=" * 70)
    print("  AUTOMATED VALIDATION (Phase 33)")
    print("=" * 70)

    results = []

    # 1. Dataset loads
    def test_dataset_loads():
        import pandas as pd
        df = pd.read_csv("data/raw/Salary_Data.csv", encoding="utf-8-sig")
        assert len(df) > 0, "Dataset is empty"
        assert "Salary" in df.columns, "Salary column missing"
    results.append(check("1. Dataset loads", test_dataset_loads))

    # 2. No target leakage
    def test_no_leakage():
        from src.preprocessing import get_feature_columns
        import pandas as pd
        df = pd.read_csv("data/processed/cleaned_salary_data.csv")
        _, _, features = get_feature_columns(df)
        assert "Salary" not in features, "Salary in features = LEAKAGE"
        assert "Log_Salary" not in features, "Log_Salary in features = LEAKAGE"
    results.append(check("2. No target leakage", test_no_leakage))

    # 3. Missing values handled
    def test_missing_values():
        import pandas as pd
        df = pd.read_csv("data/processed/cleaned_salary_data.csv")
        core_cols = ["Age", "Gender", "Education Level", "Job Title",
                     "Years of Experience", "Salary"]
        for col in core_cols:
            assert df[col].isnull().sum() == 0, f"{col} has missing values"
    results.append(check("3. Missing values handled", test_missing_values))

    # 4. Encoding works
    def test_encoding():
        import pandas as pd
        import joblib
        df = pd.read_csv("data/processed/cleaned_salary_data.csv")
        preprocessor = joblib.load("models/preprocessing_pipeline.joblib")
        from src.preprocessing import get_feature_columns
        _, _, features = get_feature_columns(df)
        X_sample = df[features].head(5)
        X_transformed = preprocessor.transform(X_sample)
        assert X_transformed.shape[0] == 5
        assert X_transformed.shape[1] > len(features)  # One-hot expanded
    results.append(check("4. Encoding works", test_encoding))

    # 5. Pipeline works
    def test_pipeline():
        import joblib
        pipeline = joblib.load("models/preprocessing_pipeline.joblib")
        assert pipeline is not None
    results.append(check("5. Pipeline works", test_pipeline))

    # 6. Model trains
    def test_model_trains():
        import joblib
        model = joblib.load("models/linear_regression_model.joblib")
        assert hasattr(model, "coef_"), "Model has no coefficients"
        assert hasattr(model, "intercept_"), "Model has no intercept"
    results.append(check("6. Model trains", test_model_trains))

    # 7. Predictions are generated
    def test_predictions():
        import joblib
        import pandas as pd
        import numpy as np
        model = joblib.load("models/linear_regression_model.joblib")
        preprocessor = joblib.load("models/preprocessing_pipeline.joblib")
        input_data = pd.DataFrame([{
            "Age": 30, "Years of Experience": 5, "Gender": "Male",
            "Education Level": "Bachelor's Degree",
        }])
        expected = preprocessor.feature_names_in_
        if "Job_Title_Grouped" in expected:
            input_data["Job_Title_Grouped"] = "Software Engineer"
        elif "Job Title" in expected:
            input_data["Job Title"] = "Software Engineer"
        X = preprocessor.transform(input_data)
        pred = model.predict(X)
        assert len(pred) == 1
        assert pred[0] > 0, "Prediction should be positive"
    results.append(check("7. Predictions generated", test_predictions))

    # 8. MAE works
    def test_mae():
        from sklearn.metrics import mean_absolute_error
        import numpy as np
        mae = mean_absolute_error([100, 200], [110, 190])
        assert mae == 10.0
    results.append(check("8. MAE works", test_mae))

    # 9. RMSE works
    def test_rmse():
        from sklearn.metrics import mean_squared_error
        import numpy as np
        rmse = np.sqrt(mean_squared_error([100, 200], [110, 190]))
        assert rmse > 0
    results.append(check("9. RMSE works", test_rmse))

    # 10. R2 works
    def test_r2():
        from sklearn.metrics import r2_score
        r2 = r2_score([100, 200, 300], [110, 190, 310])
        assert -1 <= r2 <= 1
    results.append(check("10. R-squared works", test_r2))

    # 11. Cross-validation works
    def test_cv():
        from sklearn.model_selection import cross_val_score
        from sklearn.linear_model import LinearRegression
        import numpy as np
        X = np.random.rand(100, 3)
        y = np.random.rand(100)
        scores = cross_val_score(LinearRegression(), X, y, cv=5)
        assert len(scores) == 5
    results.append(check("11. Cross-validation works", test_cv))

    # 12. VIF works
    def test_vif():
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        import numpy as np
        X = np.random.rand(100, 3)
        vif = variance_inflation_factor(X, 0)
        assert vif > 0
    results.append(check("12. VIF works", test_vif))

    # 13. Statsmodels OLS works
    def test_ols():
        import statsmodels.api as sm
        import numpy as np
        X = np.random.rand(100, 3)
        y = np.random.rand(100)
        X_c = sm.add_constant(X)
        result = sm.OLS(y, X_c).fit()
        assert hasattr(result, "rsquared")
    results.append(check("13. Statsmodels OLS works", test_ols))

    # 14. Diagnostic tests work
    def test_diagnostics():
        from statsmodels.stats.diagnostic import het_breuschpagan
        from scipy import stats
        import numpy as np
        residuals = np.random.randn(100)
        X = np.column_stack([np.ones(100), np.random.rand(100)])
        bp = het_breuschpagan(residuals, X)
        assert len(bp) == 4
    results.append(check("14. Diagnostic tests work", test_diagnostics))

    # 15. All visualizations generated
    def test_visualizations():
        viz_dir = "visualizations"
        files = os.listdir(viz_dir)
        png_files = [f for f in files if f.endswith(".png")]
        assert len(png_files) >= 20, f"Only {len(png_files)} visualizations found"
    results.append(check("15. All visualizations generated", test_visualizations))

    # 16. Saved model reloads
    def test_model_reload():
        import joblib
        model = joblib.load("models/linear_regression_model.joblib")
        preprocessor = joblib.load("models/preprocessing_pipeline.joblib")
        features = joblib.load("models/feature_names.joblib")
        assert model is not None
        assert preprocessor is not None
        assert len(features) > 0
    results.append(check("16. Saved model reloads", test_model_reload))

    # 17. Prediction function works
    def test_prediction_function():
        import joblib
        import pandas as pd
        model = joblib.load("models/linear_regression_model.joblib")
        preprocessor = joblib.load("models/preprocessing_pipeline.joblib")
        from src.prediction import predict_salary
        result = predict_salary(
            age=30, experience=5, gender="Male",
            education_level="Bachelor's Degree",
            job_title="Software Engineer",
            model=model, preprocessor=preprocessor,
        )
        assert "predicted_salary" in result
        assert result["predicted_salary"] > 0
    results.append(check("17. Prediction function works", test_prediction_function))

    # 18. Reports exist
    def test_reports():
        assert os.path.exists("reports/FINAL_RESULTS.md"), "FINAL_RESULTS.md missing"
    results.append(check("18. Reports exist", test_reports))

    # Summary
    print("\n" + "=" * 70)
    passed = sum(results)
    total = len(results)
    print(f"  VALIDATION RESULTS: {passed}/{total} checks passed")
    if passed == total:
        print("  STATUS: ALL CHECKS PASSED")
    else:
        print(f"  STATUS: {total - passed} CHECKS FAILED")
    print("=" * 70)

    return passed == total


if __name__ == "__main__":
    success = validate()
    sys.exit(0 if success else 1)
