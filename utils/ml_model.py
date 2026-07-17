"""
utils/ml_model.py
-------------------
Machine Learning utility module for the Sales Performance Analytics Dashboard.

Adds a Supervised Learning (Regression) capability that predicts the
'Sales' amount from order attributes: Category, Region, Segment,
Quantity, and Discount.

Algorithm : Linear Regression (Scikit-learn)
Type      : Supervised Learning -> Regression
Target    : Sales

This module is intentionally self-contained so the existing app.py
logic is left untouched -- app.py only imports and calls the functions
defined here.
"""

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# --------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "sales_prediction_model.pkl")

# Features used to predict Sales
FEATURE_COLUMNS = ["Category", "Region", "Segment", "Quantity", "Discount"]
CATEGORICAL_COLUMNS = ["Category", "Region", "Segment"]
TARGET_COLUMN = "Sales"


# --------------------------------------------------------------------
# 1. DATA PREPROCESSING
# --------------------------------------------------------------------
def preprocess_data(df: pd.DataFrame):
    """
    Prepares the raw sales dataframe for model training.

    Steps performed:
      1. Select only the required feature + target columns
      2. Handle missing values (drop rows with any nulls in these columns)
      3. Remove duplicate rows
      4. Encode categorical variables (Category, Region, Segment) using
         LabelEncoder
      5. Split into train/test sets
      6. Scale numeric features using StandardScaler

    Returns
    -------
    X_train_scaled, X_test_scaled, y_train, y_test, scaler, encoders (dict)
    """
    # --- Step 1: Feature selection ---
    data = df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()

    # --- Step 2: Handle missing values ---
    data = data.dropna()

    # --- Step 3: Remove duplicates ---
    data = data.drop_duplicates()

    # --- Step 4: Encode categorical variables ---
    encoders = {}
    for col in CATEGORICAL_COLUMNS:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col].astype(str))
        encoders[col] = le  # keep encoder to transform future user inputs

    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]

    # --- Step 5: Train/Test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- Step 6: Feature scaling ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, encoders


# --------------------------------------------------------------------
# 2 & 3. MODEL TRAINING (Linear Regression)
# --------------------------------------------------------------------
def train_model(df: pd.DataFrame):
    """
    Trains a Linear Regression model on the given sales dataframe and
    evaluates it on a held-out test split.

    Returns
    -------
    model, scaler, encoders, metrics (dict), (y_test, y_pred) for plotting
    """
    X_train, X_test, y_train, y_test, scaler, encoders = preprocess_data(df)

    # --- Train Linear Regression ---
    model = LinearRegression()
    model.fit(X_train, y_train)

    # --- Predictions on test set ---
    y_pred = model.predict(X_test)

    # --- 4. MODEL EVALUATION ---
    metrics = {
        "r2": r2_score(y_test, y_pred),
        "mae": mean_absolute_error(y_test, y_pred),
        "mse": mean_squared_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
    }

    return model, scaler, encoders, metrics, (y_test, y_pred)


# --------------------------------------------------------------------
# 3b. MODEL SAVING / LOADING (Joblib)
# --------------------------------------------------------------------
def save_model(model, scaler, encoders, metrics):
    """Persist the trained model bundle to disk with Joblib."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    bundle = {
        "model": model,
        "scaler": scaler,
        "encoders": encoders,
        "metrics": metrics,
    }
    joblib.dump(bundle, MODEL_PATH)


def load_model():
    """Load a previously saved model bundle, or None if not present."""
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


def get_or_train_model(df: pd.DataFrame, force_retrain: bool = False):
    """
    Loads an existing saved model if available; otherwise trains a new
    one and saves it. Set force_retrain=True to always retrain
    (e.g. when the underlying filtered dataset changes significantly).
    """
    if not force_retrain:
        bundle = load_model()
        if bundle is not None:
            return bundle["model"], bundle["scaler"], bundle["encoders"], bundle["metrics"], None

    model, scaler, encoders, metrics, test_data = train_model(df)
    save_model(model, scaler, encoders, metrics)
    return model, scaler, encoders, metrics, test_data


# --------------------------------------------------------------------
# 4. PREDICTION FOR NEW USER INPUT
# --------------------------------------------------------------------
def predict_sales(model, scaler, encoders, category, region, segment, quantity, discount):
    """
    Predicts the Sales amount for a single new order given user inputs
    from the Streamlit UI.
    """
    # Encode categorical inputs using the SAME encoders used at training time.
    # Unseen categories are safely mapped to 0 to avoid runtime errors.
    def safe_encode(le, value):
        if value in le.classes_:
            return le.transform([value])[0]
        return 0

    cat_encoded = safe_encode(encoders["Category"], category)
    region_encoded = safe_encode(encoders["Region"], region)
    segment_encoded = safe_encode(encoders["Segment"], segment)

    input_df = pd.DataFrame(
        [[cat_encoded, region_encoded, segment_encoded, quantity, discount]],
        columns=FEATURE_COLUMNS,
    )

    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    return max(prediction, 0)  # sales can't be negative