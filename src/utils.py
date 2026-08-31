"""
utils.py — Shared constants, paths, and helper functions.
============================================================
Central configuration for the entire project.
"""

import os
import warnings

# ──────────────────────────────────────────────────────────
# PROJECT PATHS
# ──────────────────────────────────────────────────────────
# Resolve project root relative to this file's location
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
VISUALIZATIONS_DIR = os.path.join(PROJECT_ROOT, "visualizations")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

# ──────────────────────────────────────────────────────────
# DATASET CONSTANTS
# ──────────────────────────────────────────────────────────
RAW_FILENAME = "Salary_Data.csv"
CLEANED_FILENAME = "cleaned_salary_data.csv"

DATASET_URL = (
    "https://raw.githubusercontent.com/Pranjali1049/"
    "Salary_Prediction/main/Salary_Data.csv"
)
DATASET_SOURCE = "Kaggle — Salary Prediction Dataset (rkiattisak)"
DATASET_KAGGLE_URL = (
    "https://www.kaggle.com/datasets/rkiattisak/salary-prediction-dataset"
)

# ──────────────────────────────────────────────────────────
# COLUMN NAMES (as they appear after cleaning)
# ──────────────────────────────────────────────────────────
TARGET = "Salary"
NUMERICAL_FEATURES = ["Age", "Years of Experience"]
CATEGORICAL_FEATURES = ["Gender", "Education Level", "Job Title"]
ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# ──────────────────────────────────────────────────────────
# MODELING CONSTANTS
# ──────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
SIGNIFICANCE_LEVEL = 0.05
SALARY_CURRENCY = "USD"
SALARY_PERIOD = "Annual"

# ──────────────────────────────────────────────────────────
# VISUALIZATION SETTINGS
# ──────────────────────────────────────────────────────────
FIGURE_DPI = 150
FIGURE_STYLE = "seaborn-v0_8-whitegrid"
COLOR_PALETTE = "viridis"
TITLE_FONTSIZE = 14
LABEL_FONTSIZE = 12

# ──────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ──────────────────────────────────────────────────────────

def ensure_dirs():
    """Create all project directories if they don't exist."""
    for d in [DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR,
              VISUALIZATIONS_DIR, REPORTS_DIR]:
        os.makedirs(d, exist_ok=True)


def get_raw_path():
    """Return absolute path to the raw dataset file."""
    return os.path.join(DATA_RAW_DIR, RAW_FILENAME)


def get_cleaned_path():
    """Return absolute path to the cleaned dataset file."""
    return os.path.join(DATA_PROCESSED_DIR, CLEANED_FILENAME)


def get_viz_path(filename):
    """Return absolute path for a visualization file."""
    return os.path.join(VISUALIZATIONS_DIR, filename)


def get_model_path(filename):
    """Return absolute path for a model file."""
    return os.path.join(MODELS_DIR, filename)


def suppress_warnings():
    """Suppress non-critical warnings for cleaner output."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning,
                            module="matplotlib")


def print_section(title):
    """Print a formatted section header for console output."""
    width = 70
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width + "\n")


def print_subsection(title):
    """Print a formatted subsection header."""
    print(f"\n--- {title} ---\n")
