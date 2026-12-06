"""Train, evaluate and save a reproducible SuperKart sales regression model."""
from pathlib import Path
import json
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
MODELS = ROOT / "models"
TARGET_NAMES = {"sales", "item_outlet_sales", "target"}

def main():
    train_path, test_path = ARTIFACTS / "train.csv", ARTIFACTS / "test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("Run python src/prepare_data.py before training.")
    train_df, test_df = pd.read_csv(train_path), pd.read_csv(test_path)
    target = next((c for c in train_df.columns if c.lower() in TARGET_NAMES), None)
    if target is None:
        raise ValueError(f"Target column not found. Columns: {list(train_df.columns)}")

    train_df[target] = pd.to_numeric(train_df[target], errors="coerce")
    test_df[target] = pd.to_numeric(test_df[target], errors="coerce")
    train_df = train_df.dropna(subset=[target])
    test_df = test_df.dropna(subset=[target])
    feature_cols = [c for c in train_df.columns if c != target]
    if not feature_cols:
        raise ValueError("No feature columns available.")

    X_train, y_train = train_df[feature_cols], train_df[target]
    X_test, y_test = test_df[feature_cols], test_df[target]
    numeric_cols = X_train.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric_pipe, numeric_cols),
        ("categorical", categorical_pipe, categorical_cols)
    ])

    candidates = {
        "RandomForest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(random_state=42)
    }
    results = []
    best_model, best_rmse, best_name = None, float("inf"), None

    for name, estimator in candidates.items():
        pipeline = Pipeline([("preprocessor", preprocess), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
        metrics = {
            "model": name,
            "mae": float(mean_absolute_error(y_test, predictions)),
            "rmse": rmse,
            "r2": float(r2_score(y_test, predictions))
        }
        results.append(metrics)
        print(metrics)
        if rmse < best_rmse:
            best_rmse, best_model, best_name = rmse, pipeline, name

    MODELS.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with open(MODELS / "best_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    report = {
        "best_model": best_name,
        "target": target,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features": feature_cols,
        "model_results": results
    }
    (ARTIFACTS / "experiment_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"Best model: {best_name} | RMSE: {best_rmse:.4f}")
    print(f"Saved model: {MODELS / 'best_model.pkl'}")

if __name__ == "__main__":
    main()
