"""
eda.py — Exploratory Data Analysis with professional visualizations.
============================================================
Phase 5: EDA — Univariate, Bivariate, and Correlation analysis.

Every plot is saved as a PNG and accompanied by an interpretation.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving files
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import (
    TARGET, NUMERICAL_FEATURES, CATEGORICAL_FEATURES,
    VISUALIZATIONS_DIR, FIGURE_DPI,
    get_viz_path, ensure_dirs, print_section, print_subsection,
)


def setup_style():
    """Configure matplotlib/seaborn for professional plots."""
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("ggplot")
    sns.set_palette("viridis")
    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": FIGURE_DPI,
    })


def save_fig(fig, filename):
    """Save a figure to the visualizations directory."""
    ensure_dirs()
    path = get_viz_path(filename)
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved: {filename}")
    return path


# ================================================================
#  UNIVARIATE ANALYSIS
# ================================================================

def plot_salary_distribution(df):
    """01 — Salary distribution histogram + KDE."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram + KDE
    axes[0].hist(df["Salary"], bins=40, color="#2196F3", edgecolor="white", alpha=0.8)
    axes[0].set_title("Salary Distribution (Histogram)")
    axes[0].set_xlabel("Annual Salary (USD)")
    axes[0].set_ylabel("Frequency")

    # KDE
    sns.kdeplot(data=df, x="Salary", ax=axes[1], fill=True, color="#2196F3", alpha=0.5)
    axes[1].set_title("Salary Distribution (KDE)")
    axes[1].set_xlabel("Annual Salary (USD)")
    axes[1].set_ylabel("Density")

    fig.suptitle("Distribution of Employee Salaries", fontsize=15, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "01_salary_distribution.png")

    # Interpretation
    skew = df["Salary"].skew()
    kurt = df["Salary"].kurtosis()
    print(f"  Interpretation: Salary skewness = {skew:.3f}, kurtosis = {kurt:.3f}")
    if abs(skew) < 0.5:
        print("  → Salary is approximately symmetric.")
    elif skew > 0:
        print("  → Salary is right-skewed (more low-salary employees).")
    else:
        print("  → Salary is left-skewed (more high-salary employees).")


def plot_age_distribution(df):
    """02 — Age distribution."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df["Age"], bins=30, color="#4CAF50", edgecolor="white", alpha=0.8)
    ax.set_title("Distribution of Employee Age", fontsize=14, fontweight="bold")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    save_fig(fig, "02_age_distribution.png")
    print(f"  Interpretation: Age ranges from {df['Age'].min():.0f} to {df['Age'].max():.0f}, "
          f"mean = {df['Age'].mean():.1f}")


def plot_experience_distribution(df):
    """03 — Years of Experience distribution."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df["Years of Experience"], bins=30, color="#FF9800",
            edgecolor="white", alpha=0.8)
    ax.set_title("Distribution of Years of Experience", fontsize=14, fontweight="bold")
    ax.set_xlabel("Years of Experience")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    save_fig(fig, "03_experience_distribution.png")
    print(f"  Interpretation: Experience ranges from {df['Years of Experience'].min():.0f} "
          f"to {df['Years of Experience'].max():.0f}, mean = {df['Years of Experience'].mean():.1f}")


def plot_salary_boxplot(df):
    """05 — Salary box plot (univariate outlier view)."""
    fig, ax = plt.subplots(figsize=(10, 4))
    bp = ax.boxplot(df["Salary"].dropna(), vert=False, patch_artist=True,
                    boxprops=dict(facecolor="#2196F3", alpha=0.6),
                    flierprops=dict(marker="o", markerfacecolor="red", markersize=4))
    ax.set_title("Salary Box Plot — Outlier Overview", fontsize=14, fontweight="bold")
    ax.set_xlabel("Annual Salary (USD)")
    fig.tight_layout()
    save_fig(fig, "05_salary_boxplot.png")

    Q1 = df["Salary"].quantile(0.25)
    Q3 = df["Salary"].quantile(0.75)
    IQR = Q3 - Q1
    n_outliers = len(df[(df["Salary"] < Q1 - 1.5*IQR) | (df["Salary"] > Q3 + 1.5*IQR)])
    print(f"  Interpretation: IQR-based outliers = {n_outliers}. "
          f"Q1=${Q1:,.0f}, Q3=${Q3:,.0f}")


def plot_education_distribution(df):
    """04 (education) — Education level count plot."""
    fig, ax = plt.subplots(figsize=(10, 5))
    order = ["High School", "Bachelor's Degree", "Master's Degree", "PhD"]
    # Only use levels that exist in data
    order = [o for o in order if o in df["Education Level"].values]
    sns.countplot(data=df, x="Education Level", order=order, ax=ax,
                  hue="Education Level", palette="viridis", legend=False)
    ax.set_title("Distribution of Education Levels", fontsize=14, fontweight="bold")
    ax.set_xlabel("Education Level")
    ax.set_ylabel("Count")
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}',
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=10)
    fig.tight_layout()
    save_fig(fig, "04_education_distribution.png")
    print(f"  Interpretation: {df['Education Level'].value_counts().idxmax()} is the most common level.")


def plot_gender_distribution(df):
    """Gender distribution (part of univariate)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(data=df, x="Gender", ax=ax, hue="Gender",
                  palette="Set2", legend=False)
    ax.set_title("Gender Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Gender")
    ax.set_ylabel("Count")
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}',
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=10)
    fig.tight_layout()
    save_fig(fig, "04b_gender_distribution.png")


def plot_job_title_distribution(df):
    """Job title distribution (top roles)."""
    fig, ax = plt.subplots(figsize=(12, 6))
    if "Job_Title_Grouped" in df.columns:
        col = "Job_Title_Grouped"
    else:
        col = "Job Title"
    top = df[col].value_counts().head(15)
    sns.barplot(x=top.values, y=top.index, ax=ax, hue=top.index,
                palette="viridis", legend=False)
    ax.set_title("Top 15 Job Titles by Frequency", fontsize=14, fontweight="bold")
    ax.set_xlabel("Count")
    ax.set_ylabel("Job Title")
    fig.tight_layout()
    save_fig(fig, "04c_job_title_distribution.png")


# ================================================================
#  BIVARIATE ANALYSIS
# ================================================================

def plot_age_vs_salary(df):
    """07 — Age vs Salary scatter plot."""
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(df["Age"], df["Salary"], alpha=0.4,
                         c=df["Years of Experience"], cmap="viridis", s=15)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Years of Experience")
    ax.set_title("Age vs. Salary", fontsize=14, fontweight="bold")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Annual Salary (USD)")
    fig.tight_layout()
    save_fig(fig, "07_age_vs_salary.png")

    corr = df["Age"].corr(df["Salary"])
    print(f"  Interpretation: Age-Salary correlation = {corr:.3f}")
    print(f"  → Age shows a {'strong' if abs(corr)>0.6 else 'moderate' if abs(corr)>0.3 else 'weak'} "
          f"positive association with salary.")


def plot_experience_vs_salary(df):
    """08 — Experience vs Salary scatter plot."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(df["Years of Experience"], df["Salary"], alpha=0.4,
               color="#FF5722", s=15)
    # Add trend line
    z = np.polyfit(df["Years of Experience"], df["Salary"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df["Years of Experience"].min(),
                         df["Years of Experience"].max(), 100)
    ax.plot(x_line, p(x_line), "k--", linewidth=2, label="Trend line")
    ax.set_title("Years of Experience vs. Salary", fontsize=14, fontweight="bold")
    ax.set_xlabel("Years of Experience")
    ax.set_ylabel("Annual Salary (USD)")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "08_experience_vs_salary.png")

    corr = df["Years of Experience"].corr(df["Salary"])
    print(f"  Interpretation: Experience-Salary correlation = {corr:.3f}")
    print(f"  → Experience is the {'strongest' if abs(corr) > 0.7 else 'a key'} "
          f"numerical predictor of salary.")


def plot_role_vs_salary(df):
    """10 — Job Role vs Salary box plot."""
    fig, ax = plt.subplots(figsize=(14, 8))
    if "Job_Title_Grouped" in df.columns:
        col = "Job_Title_Grouped"
    else:
        col = "Job Title"
    # Order by median salary
    order = df.groupby(col)["Salary"].median().sort_values(ascending=False).index[:15]
    sns.boxplot(data=df[df[col].isin(order)], x="Salary", y=col,
                order=order, ax=ax, hue=col, palette="viridis", legend=False)
    ax.set_title("Salary Distribution by Job Title (Top 15 by Median)", fontsize=14,
                 fontweight="bold")
    ax.set_xlabel("Annual Salary (USD)")
    ax.set_ylabel("Job Title")
    fig.tight_layout()
    save_fig(fig, "10_role_vs_salary.png")
    print(f"  Interpretation: Highest median salary role: {order[0]}")


def plot_education_vs_salary(df):
    """11 — Education vs Salary box plot."""
    fig, ax = plt.subplots(figsize=(10, 6))
    order = ["High School", "Bachelor's Degree", "Master's Degree", "PhD"]
    order = [o for o in order if o in df["Education Level"].values]
    sns.boxplot(data=df, x="Education Level", y="Salary", order=order,
                ax=ax, hue="Education Level", palette="viridis", legend=False)
    ax.set_title("Salary Distribution by Education Level", fontsize=14, fontweight="bold")
    ax.set_xlabel("Education Level")
    ax.set_ylabel("Annual Salary (USD)")
    fig.tight_layout()
    save_fig(fig, "11_education_vs_salary.png")

    medians = df.groupby("Education Level")["Salary"].median()
    print(f"  Interpretation: Median salary by education:")
    for lvl in order:
        if lvl in medians.index:
            print(f"    {lvl}: ${medians[lvl]:,.0f}")


def plot_gender_vs_salary(df):
    """Gender vs Salary box plot."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.boxplot(data=df, x="Gender", y="Salary", ax=ax,
                hue="Gender", palette="Set2", legend=False)
    ax.set_title("Salary Distribution by Gender", fontsize=14, fontweight="bold")
    ax.set_xlabel("Gender")
    ax.set_ylabel("Annual Salary (USD)")
    fig.tight_layout()
    save_fig(fig, "11b_gender_vs_salary.png")

    medians = df.groupby("Gender")["Salary"].median()
    print(f"  Interpretation: Median salary by gender:")
    for g in medians.index:
        print(f"    {g}: ${medians[g]:,.0f}")


def plot_experience_bucket_vs_salary(df):
    """Experience bucket vs salary box plot."""
    if "Experience_Bucket" not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(12, 6))
    order = ["0-2 yrs", "3-5 yrs", "6-10 yrs", "11-15 yrs", "16-20 yrs", "20+ yrs"]
    order = [o for o in order if o in df["Experience_Bucket"].values]
    sns.boxplot(data=df, x="Experience_Bucket", y="Salary", order=order,
                ax=ax, hue="Experience_Bucket", palette="viridis", legend=False)
    ax.set_title("Salary by Experience Bucket", fontsize=14, fontweight="bold")
    ax.set_xlabel("Experience Bucket")
    ax.set_ylabel("Annual Salary (USD)")
    fig.tight_layout()
    save_fig(fig, "09_experience_bucket_vs_salary.png")


# ================================================================
#  CORRELATION ANALYSIS
# ================================================================

def plot_correlation_heatmap(df):
    """06 — Correlation heatmap for numerical features."""
    print_subsection("Correlation Analysis")

    # Select numerical columns including engineered ones
    num_cols = ["Age", "Years of Experience", "Salary"]
    if "Education_Ordinal" in df.columns:
        num_cols.append("Education_Ordinal")

    corr_matrix = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(corr_matrix, annot=True, fmt=".3f", cmap="RdYlBu_r",
                center=0, vmin=-1, vmax=1, mask=mask,
                square=True, linewidths=1, ax=ax)
    ax.set_title("Correlation Matrix — Numerical Features", fontsize=14,
                 fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "06_correlation_heatmap.png")

    # Interpretation
    print("  Correlation matrix:")
    print(corr_matrix.to_string())

    # Find strongest correlations with salary
    salary_corr = corr_matrix["Salary"].drop("Salary").sort_values(ascending=False)
    print(f"\n  Correlations with Salary:")
    for feat, val in salary_corr.items():
        strength = "strong" if abs(val) > 0.6 else "moderate" if abs(val) > 0.3 else "weak"
        direction = "positive" if val > 0 else "negative"
        print(f"    {feat}: {val:.3f} ({strength} {direction})")

    # Multicollinearity check
    age_exp_corr = corr_matrix.loc["Age", "Years of Experience"]
    print(f"\n  ⚠ Age-Experience correlation: {age_exp_corr:.3f}")
    if abs(age_exp_corr) > 0.7:
        print("    → High correlation — potential multicollinearity concern.")
        print("    → This is expected: older employees tend to have more experience.")
    print("\n  IMPORTANT: Correlation does NOT imply causation.")

    return corr_matrix


# ================================================================
#  MASTER EDA FUNCTION
# ================================================================

def run_eda(df):
    """
    Run the complete EDA pipeline and generate all visualizations.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset with engineered features.

    Returns
    -------
    dict
        EDA results (correlation matrix, key findings).
    """
    setup_style()
    print_section("EXPLORATORY DATA ANALYSIS (Phase 5)")

    # ── Univariate ──
    print_subsection("UNIVARIATE ANALYSIS")
    plot_salary_distribution(df)
    plot_age_distribution(df)
    plot_experience_distribution(df)
    plot_education_distribution(df)
    plot_gender_distribution(df)
    plot_job_title_distribution(df)
    plot_salary_boxplot(df)

    # ── Bivariate ──
    print_subsection("BIVARIATE ANALYSIS")
    plot_age_vs_salary(df)
    plot_experience_vs_salary(df)
    plot_experience_bucket_vs_salary(df)
    plot_role_vs_salary(df)
    plot_education_vs_salary(df)
    plot_gender_vs_salary(df)

    # ── Correlation ──
    corr_matrix = plot_correlation_heatmap(df)

    results = {
        "correlation_matrix": corr_matrix,
        "salary_skewness": float(df["Salary"].skew()),
        "salary_kurtosis": float(df["Salary"].kurtosis()),
        "exp_salary_corr": float(df["Years of Experience"].corr(df["Salary"])),
        "age_salary_corr": float(df["Age"].corr(df["Salary"])),
        "age_exp_corr": float(df["Age"].corr(df["Years of Experience"])),
    }
    return results


# ──────────────────────────────────────────────────────────
# Standalone execution
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data_collection import load_dataset
    from src.data_cleaning import clean_dataset, engineer_features
    df = load_dataset()
    df_clean, _ = clean_dataset(df)
    df_feat, _ = engineer_features(df_clean)
    results = run_eda(df_feat)
