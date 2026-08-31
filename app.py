"""
app.py — Streamlit Interactive Salary Prediction Application.
============================================================
Phase 24: Interactive Demo

Launch: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import joblib

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.utils import (
    get_model_path, get_cleaned_path, SALARY_CURRENCY,
)


@st.cache_resource
def load_model():
    """Load the trained model and preprocessing pipeline."""
    model = joblib.load(get_model_path("linear_regression_model.joblib"))
    preprocessor = joblib.load(get_model_path("preprocessing_pipeline.joblib"))
    feature_names = joblib.load(get_model_path("feature_names.joblib"))
    return model, preprocessor, feature_names


@st.cache_data
def load_data():
    """Load the cleaned dataset for reference."""
    return pd.read_csv(get_cleaned_path())


def compute_prediction_interval(model, X_train, y_train, X_new, confidence=0.95):
    """Compute prediction interval for a new observation."""
    from scipy import stats

    n = X_train.shape[0]
    p = X_train.shape[1]

    y_pred_train = model.predict(X_train)
    prediction = model.predict(X_new.reshape(1, -1))[0]

    residuals = y_train - y_pred_train
    s2 = np.sum(residuals**2) / (n - p - 1)
    s = np.sqrt(s2)

    try:
        XtX_inv = np.linalg.inv(X_train.T @ X_train)
        leverage = float((X_new.reshape(1, -1) @ XtX_inv @ X_new.reshape(-1, 1))[0, 0])
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(X_train.T @ X_train)
        leverage = float((X_new.reshape(1, -1) @ XtX_inv @ X_new.reshape(-1, 1))[0, 0])

    se_pred = s * np.sqrt(1 + leverage)
    alpha = 1 - confidence
    t_crit = stats.t.ppf(1 - alpha / 2, df=n - p - 1)

    lower = prediction - t_crit * se_pred
    upper = prediction + t_crit * se_pred

    return max(0, float(lower)), float(upper), float(prediction)


def main():
    st.set_page_config(
        page_title="Employee Salary Predictor",
        page_icon="💰",
        layout="wide"
    )

    st.title("💰 Employee Salary Prediction")
    st.markdown("**Using Multiple Linear Regression** — End-Term Group Project")
    st.markdown("---")

    try:
        model, preprocessor, feature_names = load_model()
        df = load_data()
    except FileNotFoundError:
        st.error("Model files not found. Please run `python main.py` first.")
        return

    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔮 Salary Predictor", 
        "📊 Data Insights", 
        "⚙️ Model Evaluation", 
        "🧮 How It Works"
    ])

    with tab1:
        st.header("Predict Employee Salary")
        st.info("📊 **Dataset Source:** This model was trained on the **Salary Prediction Dataset** from Kaggle (6,704 records).")
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Employee Characteristics")
            age = st.slider("Age", 18, 65, 30)
            experience = st.slider("Years of Experience", 0, 40, 5)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            education = st.selectbox(
                "Education Level",
                ["High School", "Bachelor's Degree", "Master's Degree", "PhD"]
            )

            # Get available job titles from data
            if "Job_Title_Grouped" in df.columns:
                titles = sorted(df["Job_Title_Grouped"].unique().tolist())
            elif "Job Title" in df.columns:
                titles = sorted(df["Job Title"].unique().tolist())
            else:
                titles = ["Software Engineer", "Data Scientist", "Other"]

            job_title = st.selectbox("Job Title", titles)
            predict_btn = st.button("🔮 Predict Salary", type="primary", use_container_width=True)

        with col2:
            st.subheader("Prediction Results")
            if predict_btn:
                try:
                    # Build input
                    input_data = pd.DataFrame([{
                        "Age": age,
                        "Years of Experience": experience,
                        "Gender": gender,
                        "Education Level": education,
                    }])

                    # Add job title column
                    expected_features = preprocessor.feature_names_in_
                    if "Job_Title_Grouped" in expected_features:
                        input_data["Job_Title_Grouped"] = job_title
                    elif "Job Title" in expected_features:
                        input_data["Job Title"] = job_title

                    X_processed = preprocessor.transform(input_data)
                    predicted_salary = model.predict(X_processed)[0]

                    # Main content
                    usd_to_inr = 83.0 # Approximate conversion rate
                    salary_inr = predicted_salary * usd_to_inr
                    st.success(f"### Predicted Salary: **${predicted_salary:,.0f} USD** (≈ ₹{salary_inr:,.0f} INR)")

                    # Prediction interval
                    try:
                        prep_df = df.copy()
                        y_train = prep_df["Salary"].values
                        feat_cols = [c for c in expected_features]
                        X_train_raw = prep_df[feat_cols]
                        X_train_proc = preprocessor.transform(X_train_raw)

                        lower, upper, _ = compute_prediction_interval(
                            model, X_train_proc, y_train, X_processed[0]
                        )
                        st.info(f"📊 **95% Prediction Interval:** ${max(0, lower):,.0f} — ${upper:,.0f}")
                        st.caption("This means we are 95% confident the actual salary falls within this range based on historical data.")
                    except Exception as e:
                        st.error(f"Prediction interval could not be computed. Error: {e}")

                    st.markdown("---")
                    st.markdown("### 🧮 Exact Calculation for this Prediction")
                    st.markdown("Here is exactly how the model arrived at this number using the Linear Regression formula:")
                    
                    st.latex(r"Salary = \beta_0 + \beta_1(Age) + \beta_2(Experience) + \dots")
                    
                    intercept = model.intercept_
                    contributions = X_processed[0] * model.coef_
                    
                    st.markdown(f"- **Base Salary (Intercept):** ${intercept:,.0f}")
                    st.markdown("- **Feature Contributions (Scaled input × Coefficient):**")
                    
                    # Get correct feature names for the one-hot encoded array
                    processed_features = preprocessor.get_feature_names_out()
                    # Clean up names from ColumnTransformer (e.g. "remainder__Age" -> "Age")
                    clean_features = [f.split("__")[-1] for f in processed_features]
                    
                    # Create a dataframe to sort and display contributions nicely
                    contrib_df = pd.DataFrame({
                        "Feature": clean_features,
                        "Contribution": contributions
                    })
                    # Show only non-zero contributions, sorted by absolute magnitude
                    contrib_df['AbsContrib'] = contrib_df['Contribution'].abs()
                    contrib_df = contrib_df[contrib_df['AbsContrib'] > 0].sort_values("AbsContrib", ascending=False)
                    
                    # 1. Text breakdown
                    for _, row in contrib_df.iterrows():
                        feat = row['Feature']
                        val = row['Contribution']
                        sign = "+" if val >= 0 else "-"
                        st.markdown(f"  - `{feat}`: **{sign} ${abs(val):,.0f}**")
                        
                    # 2. Visual Representation
                    st.markdown("#### 📊 Visual Breakdown of Salary Estimation")
                    
                    import matplotlib.pyplot as plt
                    
                    # Prepare data for plotting (Top 10 most impactful features)
                    plot_df = contrib_df.head(10).copy()
                    plot_df = plot_df.sort_values("Contribution", ascending=True)
                    
                    # Create horizontal bar chart
                    plt.style.use('dark_background') # Better contrast for Streamlit dark mode
                    fig, ax = plt.subplots(figsize=(8, 5))
                    colors = ['#2ecc71' if x > 0 else '#e74c3c' for x in plot_df['Contribution']]
                    bars = ax.barh(plot_df['Feature'], plot_df['Contribution'], color=colors)
                    
                    # Formatting
                    ax.set_title(f'Impact of Your Characteristics on Salary\n(Starting Base Salary: ${intercept:,.0f})', pad=15, fontweight='bold', color='white')
                    ax.set_xlabel('Contribution ($)', color='white')
                    ax.grid(axis='x', linestyle='--', alpha=0.3)
                    
                    # Add data labels
                    for bar in bars:
                        width = bar.get_width()
                        x_offset = width + (2000 if width > 0 else -2000)
                        ha = 'left' if width > 0 else 'right'
                        ax.text(x_offset, bar.get_y() + bar.get_height()/2, f'${width:,.0f}', 
                                va='center', ha=ha, fontweight='bold', fontsize=9, color='white')
                                
                    plt.margins(x=0.25) # Add margin so labels aren't cut off
                    fig.patch.set_facecolor('#0E1117') # Streamlit background color
                    ax.set_facecolor('#0E1117')
                    
                    st.pyplot(fig)
                    
                    # 3. Model Confidence & Metrics
                    st.markdown("---")
                    st.markdown("### 🏅 Model Confidence & Financial Error Rates")
                    st.markdown("In finance, it's critical to know the 'error rate' (the expected difference between estimation and reality). Based on historical testing, here is how much this model deviates:")
                    
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Predictive Accuracy (R²)", "79.16%", "Of salary variance explained")
                    m2.metric("Avg Dollar Error (MAE)", "± $17,683", "Average difference from reality", delta_color="inverse")
                    m3.metric("Error Rate (MAPE)", "± 17.35%", "Average percentage difference", delta_color="inverse")
                    m4.metric("Max Penalty Error (RMSE)", "± $23,432", "Root Mean Squared Error", delta_color="inverse")
                    
                    st.markdown("**Test Set (Reality vs. Estimation):**")
                    scatter_path = os.path.join(PROJECT_ROOT, "visualizations", "15b_actual_vs_predicted_test.png")
                    if os.path.exists(scatter_path):
                        st.image(scatter_path, caption="Dots close to the red dashed line indicate highly accurate predictions.")
                        
                    st.caption("*(Note: An optional classification extension on this dataset achieved an ROC-AUC of 0.9654 for predicting above/below median salary).*")

                except Exception as e:
                    st.error(f"Prediction error: {e}")
            else:
                st.info("👈 Enter the employee characteristics on the left and click **Predict Salary**.")
                
                # Show the what-if visual as a placeholder
                what_if_path = os.path.join(PROJECT_ROOT, "visualizations", "22_what_if_analysis.png")
                if os.path.exists(what_if_path):
                    st.image(what_if_path, caption="Example What-If Salary Scenarios")

    with tab2:
        st.header("Exploratory Data Analysis (EDA)")
        st.markdown("Before building the model, we analyzed the historical dataset to find patterns.")
        
        c1, c2 = st.columns(2)
        with c1:
            heatmap_path = os.path.join(PROJECT_ROOT, "visualizations", "06_correlation_heatmap.png")
            if os.path.exists(heatmap_path):
                st.image(heatmap_path, caption="Correlation Heatmap - Shows Experience is the strongest predictor")
                
            edu_path = os.path.join(PROJECT_ROOT, "visualizations", "11_education_vs_salary.png")
            if os.path.exists(edu_path):
                st.image(edu_path, caption="Salary Distribution by Education Level")
                
        with c2:
            exp_path = os.path.join(PROJECT_ROOT, "visualizations", "08_experience_vs_salary.png")
            if os.path.exists(exp_path):
                st.image(exp_path, caption="Years of Experience vs Salary - Clear linear relationship")
                
            dist_path = os.path.join(PROJECT_ROOT, "visualizations", "01_salary_distribution.png")
            if os.path.exists(dist_path):
                st.image(dist_path, caption="Overall Salary Distribution in the Dataset")

    with tab3:
        st.header("Model Evaluation & Interpretation")
        st.markdown("How well does the Multiple Linear Regression model perform?")
        
        c1, c2 = st.columns(2)
        with c1:
            actual_pred_path = os.path.join(PROJECT_ROOT, "visualizations", "15b_actual_vs_predicted_test.png")
            if os.path.exists(actual_pred_path):
                st.image(actual_pred_path, caption="Actual vs Predicted Salaries (Test Data)")
                st.markdown("**Test R² Score: ~0.79** (Explains 79% of variance)")
                
        with c2:
            coef_path = os.path.join(PROJECT_ROOT, "visualizations", "19_coefficient_plot.png")
            if os.path.exists(coef_path):
                st.image(coef_path, caption="Top Model Coefficients (Feature Importance)")
                st.markdown("**Interpretation:** These are the exact dollar weights assigned to each feature.")

    with tab4:
        st.header("Core Mathematical Calculations")
        st.markdown("""
        ### 1. Preprocessing (Standard Scaling & One-Hot Encoding)
        Before prediction, raw text features are converted into a mathematical matrix.
        - **Numerical Features (Age, Experience):** $X_{scaled} = \\frac{X - \\mu}{\\sigma}$
        - **Categorical Features:** Converted to 1s and 0s (One-Hot Encoding with `drop='first'` to prevent perfect multicollinearity).
        
        ### 2. The Linear Regression Equation
        The model uses Ordinary Least Squares (OLS) to find the line of best fit by minimizing the Sum of Squared Residuals (SSR).
        
        $Salary = \\beta_0 + \\beta_1(Age) + \\beta_2(Experience) + \\beta_3(Gender) + ... + \\beta_n(JobTitle)$
        
        ### 3. Prediction Intervals (Uncertainty Quantification)
        Instead of a single number, we calculate a 95% confidence bound using:
        
        $\\hat{y} \\pm t_{\\alpha/2, n-p-1} \\times s \\times \\sqrt{1 + x_0^T(X^TX)^{-1}x_0}$
        
        - $s$: Residual standard error
        - $x_0^T(X^TX)^{-1}x_0$: The leverage of the new observation
        
        ### 4. Evaluation Metrics
        - **MAE (Mean Absolute Error):** $\\frac{1}{n} \\sum |y_i - \\hat{y}_i|$ (On average, how many dollars off is the prediction?)
        - **$R^2$ (Coefficient of Determination):** $1 - \\frac{SSR}{SST}$ (Percentage of salary variance explained by the model)
        """)

if __name__ == "__main__":
    main()
