"""
diagnostics.py — Regression diagnostics, VIF, and assumption testing.
============================================================
Phase 13: VIF Analysis
Phase 14: Regression Assumptions
Phase 18: Regression Visuals (diagnostic plots)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor, OLSInfluence

from src.utils import (
    SIGNIFICANCE_LEVEL, FIGURE_DPI,
    get_viz_path, ensure_dirs, print_section, print_subsection,
)
from src.eda import setup_style, save_fig


# ================================================================
#  PHASE 13 — VIF ANALYSIS
# ================================================================

def calculate_vif(X_train_processed, feature_names, numerical_features):
    """
    Calculate Variance Inflation Factor for predictor variables.

    VIF is calculated for the NUMERICAL features and a sensible subset
    of categorical features. Computing VIF on every one-hot column
    individually is statistically questionable — we note this.

    Parameters
    ----------
    X_train_processed : np.ndarray
    feature_names : list
    numerical_features : list

    Returns
    -------
    pd.DataFrame
        VIF table with Feature, VIF, Interpretation.
    """
    print_section("VIF ANALYSIS (Phase 13)")

    # Identify numerical feature indices
    num_indices = [i for i, name in enumerate(feature_names)
                   if name in numerical_features]

    # Calculate VIF for numerical features
    X_num = X_train_processed[:, num_indices] if len(num_indices) > 0 else X_train_processed

    # If we have very few numerical features, include all for VIF
    # For a robust analysis, compute VIF on the full feature matrix
    # but only interpret numerical VIFs seriously
    print_subsection("VIF for Numerical Features")
    print("Note: VIF is most meaningful for numerical predictors.")
    print("For one-hot encoded categoricals, high VIF among dummy variables")
    print("is expected (they sum to 1) and does not indicate a problem.\n")

    vif_data = []

    # Compute VIF for all features
    n_features = X_train_processed.shape[1]

    if n_features <= 50:  # Only compute if reasonable number of features
        for i in range(n_features):
            try:
                vif_val = variance_inflation_factor(X_train_processed, i)
                is_numerical = feature_names[i] in numerical_features
                vif_data.append({
                    "Feature": feature_names[i],
                    "VIF": round(vif_val, 2),
                    "Type": "Numerical" if is_numerical else "Categorical (One-Hot)",
                })
            except Exception:
                vif_data.append({
                    "Feature": feature_names[i],
                    "VIF": np.nan,
                    "Type": "Error",
                })
    else:
        # Too many features — compute only for numerical
        print(f"  {n_features} features total — computing VIF for numerical only.")
        for idx in num_indices:
            try:
                vif_val = variance_inflation_factor(X_train_processed, idx)
                vif_data.append({
                    "Feature": feature_names[idx],
                    "VIF": round(vif_val, 2),
                    "Type": "Numerical",
                })
            except Exception:
                vif_data.append({
                    "Feature": feature_names[idx],
                    "VIF": np.nan,
                    "Type": "Numerical",
                })

    vif_df = pd.DataFrame(vif_data)

    # Add interpretation
    def interpret_vif(vif):
        if pd.isna(vif):
            return "Could not compute"
        elif vif < 5:
            return "No concern"
        elif vif < 10:
            return "Moderate — investigate"
        else:
            return "High — potential multicollinearity"

    vif_df["Interpretation"] = vif_df["VIF"].apply(interpret_vif)

    print(vif_df.to_string(index=False))

    # Analysis
    print_subsection("VIF Analysis")
    high_vif = vif_df[(vif_df["VIF"] >= 5) & (vif_df["Type"] == "Numerical")]
    if len(high_vif) > 0:
        print("⚠ Numerical features with VIF ≥ 5:")
        for _, row in high_vif.iterrows():
            print(f"  • {row['Feature']}: VIF = {row['VIF']}")
        print("\nInvestigation:")
        print("  Age and Years of Experience are conceptually related —")
        print("  older employees tend to have more experience.")
        print("  This correlation is EXPECTED and well-documented.")
        print("\n  Decision: RETAIN both variables because:")
        print("  1. Both have distinct business meaning")
        print("  2. Removing either would lose important information")
        print("  3. Multicollinearity inflates standard errors but does NOT")
        print("     bias coefficient estimates")
        print("  4. For PREDICTION (our goal), multicollinearity is less")
        print("     problematic than for INFERENCE")
    else:
        print("✓ No numerical features have concerning VIF (≥ 5).")

    print(f"\n⚠ VIF thresholds (5, 10) are GUIDELINES, not hard rules.")
    print(f"  Context matters more than arbitrary cutoffs.")

    # VIF visualization
    setup_style()
    # Filter to show manageable number of features
    vif_plot = vif_df.head(20).sort_values("VIF", ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(6, len(vif_plot) * 0.4)))
    colors = ["#f44336" if v >= 10 else "#FF9800" if v >= 5 else "#4CAF50"
              for v in vif_plot["VIF"]]
    ax.barh(vif_plot["Feature"], vif_plot["VIF"], color=colors)
    ax.axvline(x=5, color="orange", linestyle="--", label="VIF = 5 (moderate)")
    ax.axvline(x=10, color="red", linestyle="--", label="VIF = 10 (high)")
    ax.set_title("Variance Inflation Factor (VIF) Analysis", fontsize=14,
                 fontweight="bold")
    ax.set_xlabel("VIF")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "20_vif.png")

    return vif_df


# ================================================================
#  PHASE 14 — REGRESSION ASSUMPTIONS
# ================================================================

def check_assumptions(model, X_train, y_train, feature_names, ols_model=None):
    """
    Comprehensive regression assumption testing.

    Tests:
    1. Linearity
    2. Independence
    3. Homoscedasticity (Breusch-Pagan)
    4. Multicollinearity (VIF — already done)
    5. Residual Normality (Shapiro-Wilk, Q-Q plot)

    Parameters
    ----------
    model : LinearRegression
    X_train : np.ndarray
    y_train : pd.Series
    feature_names : list
    ols_model : statsmodels OLS result (optional)

    Returns
    -------
    dict
        Assumption test results.
    """
    print_section("REGRESSION ASSUMPTIONS (Phase 14)")

    y_pred = model.predict(X_train)
    residuals = y_train.values - y_pred
    results = {}

    # ──────────────────────────────────────────────────────
    # 1. LINEARITY
    # ──────────────────────────────────────────────────────
    print_subsection("1. Linearity")
    print("Check: Residuals vs. Predicted should show no systematic pattern.")
    # Plot residuals vs predicted
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(y_pred, residuals, alpha=0.4, s=10, color="#2196F3")
    ax.axhline(y=0, color="red", linewidth=2, linestyle="--")
    ax.set_title("Residuals vs. Predicted Values — Linearity Check",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Salary (USD)")
    ax.set_ylabel("Residuals (USD)")
    fig.tight_layout()
    save_fig(fig, "16_residual_plot.png")

    # Simple linearity check: correlation between predicted and residuals
    pred_resid_corr = np.corrcoef(y_pred, residuals)[0, 1]
    results["linearity"] = {
        "pred_resid_correlation": float(pred_resid_corr),
        "conclusion": "Approximately linear" if abs(pred_resid_corr) < 0.1
                      else "Some non-linearity detected"
    }
    print(f"  Predicted-Residual correlation: {pred_resid_corr:.4f}")
    print(f"  Conclusion: {results['linearity']['conclusion']}")

    # ──────────────────────────────────────────────────────
    # 2. INDEPENDENCE
    # ──────────────────────────────────────────────────────
    print_subsection("2. Independence of Residuals")
    print("  This dataset contains cross-sectional data (not time-series).")
    print("  Independence is assumed by the sampling design.")
    print("  No Durbin-Watson test needed (no temporal ordering).")
    results["independence"] = {
        "conclusion": "Assumed — cross-sectional data with no temporal ordering"
    }

    # ──────────────────────────────────────────────────────
    # 3. HOMOSCEDASTICITY (Breusch-Pagan Test)
    # ──────────────────────────────────────────────────────
    print_subsection("3. Homoscedasticity (Constant Variance)")

    import statsmodels.api as sm_api
    X_with_const = sm_api.add_constant(X_train)

    try:
        bp_stat, bp_pvalue, bp_fstat, bp_fpvalue = het_breuschpagan(
            residuals, X_with_const
        )
        results["homoscedasticity"] = {
            "bp_statistic": float(bp_stat),
            "bp_pvalue": float(bp_pvalue),
            "conclusion": ("Homoscedastic (constant variance)" if bp_pvalue >= SIGNIFICANCE_LEVEL
                           else "Heteroscedastic (non-constant variance)")
        }
        print(f"  Breusch-Pagan test:")
        print(f"    Test statistic: {bp_stat:.4f}")
        print(f"    p-value:        {bp_pvalue:.4f}")
        print(f"    Conclusion:     {results['homoscedasticity']['conclusion']}")
        if bp_pvalue < SIGNIFICANCE_LEVEL:
            print(f"    → p < {SIGNIFICANCE_LEVEL}: Evidence of heteroscedasticity.")
            print(f"    → Coefficients are still unbiased but standard errors may be")
            print(f"      unreliable. Consider robust standard errors for inference.")
    except Exception as e:
        print(f"  Breusch-Pagan test failed: {e}")
        results["homoscedasticity"] = {
            "conclusion": "Test could not be performed"
        }

    # Scale-Location plot
    fig, ax = plt.subplots(figsize=(10, 6))
    standardized_resid = residuals / np.std(residuals)
    ax.scatter(y_pred, np.sqrt(np.abs(standardized_resid)),
               alpha=0.4, s=10, color="#FF5722")
    ax.set_title("Scale-Location Plot — Homoscedasticity Check",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Salary (USD)")
    ax.set_ylabel("√|Standardized Residuals|")
    # Add smoothed trend
    try:
        from numpy.polynomial import polynomial as P
        sorted_idx = np.argsort(y_pred)
        coefs = P.polyfit(y_pred[sorted_idx], np.sqrt(np.abs(standardized_resid[sorted_idx])), 2)
        x_smooth = np.linspace(y_pred.min(), y_pred.max(), 100)
        y_smooth = P.polyval(x_smooth, coefs)
        ax.plot(x_smooth, y_smooth, color="red", linewidth=2)
    except Exception:
        pass
    fig.tight_layout()
    save_fig(fig, "16b_scale_location.png")

    # ──────────────────────────────────────────────────────
    # 4. NORMALITY OF RESIDUALS
    # ──────────────────────────────────────────────────────
    print_subsection("4. Normality of Residuals")

    # Shapiro-Wilk test (use sample if n > 5000)
    if len(residuals) > 5000:
        sample = np.random.RandomState(42).choice(residuals, 5000, replace=False)
        sw_stat, sw_pvalue = stats.shapiro(sample)
        print(f"  (Shapiro-Wilk on random sample of 5000 due to large N)")
    else:
        sw_stat, sw_pvalue = stats.shapiro(residuals)

    results["normality"] = {
        "shapiro_statistic": float(sw_stat),
        "shapiro_pvalue": float(sw_pvalue),
        "residual_skewness": float(pd.Series(residuals).skew()),
        "residual_kurtosis": float(pd.Series(residuals).kurtosis()),
        "conclusion": ("Approximately normal" if sw_pvalue >= SIGNIFICANCE_LEVEL
                        else "Departs from normality")
    }
    print(f"  Shapiro-Wilk test:")
    print(f"    Statistic: {sw_stat:.4f}")
    print(f"    p-value:   {sw_pvalue:.4f}")
    print(f"  Residual skewness: {results['normality']['residual_skewness']:.4f}")
    print(f"  Residual kurtosis: {results['normality']['residual_kurtosis']:.4f}")
    print(f"  Conclusion: {results['normality']['conclusion']}")
    if sw_pvalue < SIGNIFICANCE_LEVEL:
        print(f"  → With large samples, even small departures from normality are")
        print(f"    detected. The Central Limit Theorem helps — coefficients are")
        print(f"    still approximately valid for large N.")

    # Residual distribution histogram
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(residuals, bins=40, density=True, color="#2196F3",
            edgecolor="white", alpha=0.8, label="Residuals")
    # Overlay normal curve
    x_norm = np.linspace(residuals.min(), residuals.max(), 100)
    ax.plot(x_norm, stats.norm.pdf(x_norm, residuals.mean(), residuals.std()),
            color="red", linewidth=2, label="Normal distribution")
    ax.set_title("Residual Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Residual (USD)")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "17_residual_distribution.png")

    # Q-Q Plot
    fig, ax = plt.subplots(figsize=(8, 8))
    stats.probplot(residuals, dist="norm", plot=ax)
    ax.set_title("Q-Q Plot — Normality of Residuals", fontsize=14, fontweight="bold")
    ax.get_lines()[0].set_markersize(3)
    ax.get_lines()[0].set_alpha(0.5)
    fig.tight_layout()
    save_fig(fig, "18_qq_plot.png")

    # ──────────────────────────────────────────────────────
    # 5. ACTUAL VS PREDICTED
    # ──────────────────────────────────────────────────────
    print_subsection("5. Actual vs. Predicted Plot")
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(y_train, y_pred, alpha=0.4, s=10, color="#2196F3",
               label="Predictions")
    # Reference line (ideal)
    min_val = min(y_train.min(), y_pred.min())
    max_val = max(y_train.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2,
            label="Ideal (y = ŷ)")
    ax.set_title("Actual vs. Predicted Salary (Training Set)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Actual Salary (USD)")
    ax.set_ylabel("Predicted Salary (USD)")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "15_actual_vs_predicted.png")

    # ──────────────────────────────────────────────────────
    # 6. COOK'S DISTANCE
    # ──────────────────────────────────────────────────────
    print_subsection("6. Cook's Distance — Influential Observations")

    import statsmodels.api as sm_api
    try:
        ols_for_influence = sm_api.OLS(y_train.values, X_with_const).fit()
        influence = OLSInfluence(ols_for_influence)
        cooks_d = influence.cooks_distance[0]

        threshold = 4 / len(y_train)
        n_influential = np.sum(cooks_d > threshold)

        print(f"  Cook's distance threshold: {threshold:.6f} (4/n)")
        print(f"  Observations exceeding threshold: {n_influential}")
        print(f"  Max Cook's distance: {cooks_d.max():.6f}")

        if n_influential > 0:
            print(f"  → {n_influential} influential points detected.")
            print(f"    These may disproportionately affect the model but are")
            print(f"    NOT automatically removed — they may be genuine data.")

        results["cooks_distance"] = {
            "threshold": float(threshold),
            "n_influential": int(n_influential),
            "max_cooks_d": float(cooks_d.max()),
        }

        # Cook's distance plot
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.stem(range(len(cooks_d)), cooks_d, markerfmt=",", linefmt="C0-",
                basefmt="C0-")
        ax.axhline(y=threshold, color="red", linestyle="--",
                   label=f"Threshold (4/n = {threshold:.4f})")
        ax.set_title("Cook's Distance — Influential Observations",
                     fontsize=14, fontweight="bold")
        ax.set_xlabel("Observation Index")
        ax.set_ylabel("Cook's Distance")
        ax.legend()
        fig.tight_layout()
        save_fig(fig, "21_cooks_distance.png")

        # Leverage plot
        leverage = influence.hat_matrix_diag
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(leverage, standardized_resid, alpha=0.4, s=10, color="#FF5722")
        ax.axhline(y=0, color="gray", linestyle="--")
        ax.set_title("Leverage vs. Standardized Residuals",
                     fontsize=14, fontweight="bold")
        ax.set_xlabel("Leverage")
        ax.set_ylabel("Standardized Residuals")
        fig.tight_layout()
        save_fig(fig, "21b_leverage_plot.png")

    except Exception as e:
        print(f"  Cook's distance computation failed: {e}")
        results["cooks_distance"] = {"conclusion": "Could not compute"}

    # ──────────────────────────────────────────────────────
    # SUMMARY TABLE
    # ──────────────────────────────────────────────────────
    print_subsection("ASSUMPTION SUMMARY TABLE")
    summary_rows = [
        ("Linearity", "Residual plot", results.get("linearity", {}).get("conclusion", "N/A")),
        ("Independence", "Cross-sectional data", results.get("independence", {}).get("conclusion", "N/A")),
        ("Homoscedasticity", "Breusch-Pagan test", results.get("homoscedasticity", {}).get("conclusion", "N/A")),
        ("Multicollinearity", "VIF", "See Phase 13 VIF analysis"),
        ("Normality", "Shapiro-Wilk + Q-Q", results.get("normality", {}).get("conclusion", "N/A")),
    ]
    summary_df = pd.DataFrame(summary_rows,
                               columns=["Assumption", "Test/Plot", "Result"])
    print(summary_df.to_string(index=False))

    return results


def plot_test_actual_vs_predicted(model, X_test, y_test):
    """Plot actual vs predicted for the TEST set."""
    setup_style()
    y_pred = model.predict(X_test)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(y_test, y_pred, alpha=0.4, s=10, color="#4CAF50",
               label="Predictions (Test)")
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2,
            label="Ideal (y = ŷ)")
    ax.set_title("Actual vs. Predicted Salary (Test Set)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Actual Salary (USD)")
    ax.set_ylabel("Predicted Salary (USD)")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "15b_actual_vs_predicted_test.png")
