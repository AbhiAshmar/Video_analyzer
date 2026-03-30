"""
Model Trainer for Video Intelligence Testing System
Trains RandomForest regressors for all 5 testing types and saves them.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from data.generate_data import (
    generate_movie_data,
    generate_ad_data,
    generate_concept_data,
    generate_ux_data,
)

MODEL_DIR = os.path.join(os.path.dirname(__file__))
os.makedirs(MODEL_DIR, exist_ok=True)


def save_artifact(name, obj):
    path = os.path.join(MODEL_DIR, f"{name}.pkl")
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"  💾 Saved {name}.pkl")


def load_artifact(name):
    path = os.path.join(MODEL_DIR, f"{name}.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)


def encode_categoricals(df, cat_cols, encoders=None, fit=True):
    df = df.copy()
    if encoders is None:
        encoders = {}
    for col in cat_cols:
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            df[col] = df[col].astype(str).map(
                lambda x: le.transform([x])[0] if x in le.classes_ else -1
            )
    return df, encoders


def train_and_evaluate(X_train, X_test, y_train, y_test, target_names):
    model = MultiOutputRegressor(
        RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("  📊 Evaluation:")
    for i, tgt in enumerate(target_names):
        mae = mean_absolute_error(y_test[:, i], y_pred[:, i])
        r2 = r2_score(y_test[:, i], y_pred[:, i])
        print(f"     {tgt:30s}  MAE={mae:.2f}  R²={r2:.3f}")
    return model


# ─────────────────────────────────────────────────────────────
# MOVIE MODEL
# ─────────────────────────────────────────────────────────────
def train_movie_model():
    print("\n🎬 Training Movie Model...")
    df = generate_movie_data()
    cat_cols = ["genre", "platform", "demographics"]
    targets = ["expected_views", "engagement_rate", "retention_rate", "hook_effectiveness", "ctr"]
    df, encoders = encode_categoricals(df, cat_cols)
    X = df[cat_cols + ["duration"]].values
    y = df[targets].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = train_and_evaluate(X_train, X_test, y_train, y_test, targets)
    save_artifact("movie_model", model)
    save_artifact("movie_encoders", encoders)
    save_artifact("movie_targets", targets)
    save_artifact("movie_features", cat_cols + ["duration"])


# ─────────────────────────────────────────────────────────────
# AD MODEL
# ─────────────────────────────────────────────────────────────
def train_ad_model():
    print("\n📣 Training Ad Model...")
    df = generate_ad_data()
    cat_cols = ["platform", "theme", "banner_style", "demographics", "category"]
    targets = ["expected_views", "engagement_rate", "retention_rate", "hook_effectiveness", "ctr"]
    df, encoders = encode_categoricals(df, cat_cols)
    X = df[cat_cols + ["duration"]].values
    y = df[targets].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = train_and_evaluate(X_train, X_test, y_train, y_test, targets)
    save_artifact("ad_model", model)
    save_artifact("ad_encoders", encoders)
    save_artifact("ad_targets", targets)
    save_artifact("ad_features", cat_cols + ["duration"])


# ─────────────────────────────────────────────────────────────
# CONCEPT MODEL
# ─────────────────────────────────────────────────────────────
def train_concept_model():
    print("\n💡 Training Concept Model...")
    df = generate_concept_data()
    cat_cols = ["category", "theme", "platform", "demographics"]
    targets = ["acceptance_score", "market_fit_score", "audience_interest_score", "estimated_views"]
    df, encoders = encode_categoricals(df, cat_cols)
    X = df[cat_cols + ["concept_length"]].values
    y = df[targets].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = train_and_evaluate(X_train, X_test, y_train, y_test, targets)
    save_artifact("concept_model", model)
    save_artifact("concept_encoders", encoders)
    save_artifact("concept_targets", targets)
    save_artifact("concept_features", cat_cols + ["concept_length"])


# ─────────────────────────────────────────────────────────────
# UX MODEL
# ─────────────────────────────────────────────────────────────
def train_ux_model():
    print("\n🖥️ Training UX Model...")
    df = generate_ux_data()
    cat_cols = ["platform", "task_type"]
    targets = ["usability_score", "dropoff_rate", "task_success_rate"]
    df, encoders = encode_categoricals(df, cat_cols)
    numeric_cols = ["session_duration", "click_count", "scroll_depth", "error_rate"]
    X = df[cat_cols + numeric_cols].values
    y = df[targets].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = train_and_evaluate(X_train, X_test, y_train, y_test, targets)
    save_artifact("ux_model", model)
    save_artifact("ux_encoders", encoders)
    save_artifact("ux_targets", targets)
    save_artifact("ux_features", cat_cols + numeric_cols)


if __name__ == "__main__":
    train_movie_model()
    train_ad_model()
    train_concept_model()
    train_ux_model()
    print("\n✅ All models trained and saved!")
