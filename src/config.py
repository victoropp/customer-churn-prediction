"""Configuration settings for the customer churn prediction project."""
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Data files
DATASET_FILE = RAW_DATA_DIR / "E Commerce Dataset.xlsx"
TRAIN_FILE = SPLITS_DIR / "train.csv"
VAL_FILE = SPLITS_DIR / "val.csv"
TEST_FILE = SPLITS_DIR / "test.csv"

# Model files
BEST_MODEL_FILE = MODELS_DIR / "best_model.joblib"
METRICS_FILE = MODELS_DIR / "metrics.json"
THRESHOLD_FILE = MODELS_DIR / "optimal_threshold.json"
SHAP_VALUES_FILE = MODELS_DIR / "shap_values.pkl"
FEATURE_IMPORTANCE_FILE = MODELS_DIR / "feature_importance.csv"

# Target variable
TARGET_COL = "Churn"
ID_COL = "CustomerID"

# Feature groups
NUMERIC_FEATURES = [
    "Tenure", "WarehouseToHome", "HourSpendOnApp", 
    "NumberOfDeviceRegistered", "SatisfactionScore", "NumberOfAddress",
    "OrderAmountHikeFromlastYear", "CouponUsed", "OrderCount", 
    "DaySinceLastOrder", "CashbackAmount"
]

CATEGORICAL_FEATURES = [
    "PreferredLoginDevice", "PreferredPaymentMode", "Gender",
    "PreferedOrderCat", "MaritalStatus"
]

ORDINAL_FEATURES = {
    "CityTier": [1, 2, 3]
}

BINARY_FEATURES = ["Complain"]

# Model training parameters
RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
CV_FOLDS = 5

# Cost-sensitive learning
DEFAULT_FN_COST = 10.0  # Cost of missing a churner (False Negative)
DEFAULT_FP_COST = 1.0   # Cost of false alarm (False Positive)

# Model hyperparameters
MODELS_CONFIG = {
    "lightgbm": {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 7,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": RANDOM_STATE,
        "verbose": -1
    },
    "xgboost": {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": RANDOM_STATE,
        "eval_metric": "logloss"
    },
    "catboost": {
        "iterations": 200,
        "learning_rate": 0.05,
        "depth": 6,
        "random_state": RANDOM_STATE,
        "verbose": False
    },
    "random_forest": {
        "n_estimators": 200,
        "max_depth": 10,
        "min_samples_split": 10,
        "min_samples_leaf": 5,
        "random_state": RANDOM_STATE,
        "n_jobs": -1
    },
    "gradient_boosting": {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 5,
        "subsample": 0.8,
        "random_state": RANDOM_STATE
    },
    "logistic_regression": {
        "max_iter": 1000,
        "random_state": RANDOM_STATE,
        "solver": "lbfgs"
    }
}

# Business metrics
AVG_CUSTOMER_LIFETIME_VALUE = 1000  # Average CLV in dollars
RETENTION_INCENTIVE_COST = 100      # Cost of retention campaign per customer
