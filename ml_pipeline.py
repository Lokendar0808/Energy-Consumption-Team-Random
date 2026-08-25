"""ENERGYWISE AI - complete Python machine-learning pipeline.

Run from this project folder:
    pip install -r requirements.txt
    python ml_pipeline.py

The script reads only the included real Energy_dataset.csv and writes all
generated outputs to ./artifacts. It never creates replacement/sample data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Energy_dataset.csv"
ARTIFACT_DIR = ROOT / "artifacts"
TARGET = "energy_kWh"
RANDOM_STATE = 42


def load_and_clean_data(path: Path) -> pd.DataFrame:
    """Load the real CSV and validate the field needed for prediction."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    try:
        data = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Unable to read the CSV: {exc}") from exc
    if data.empty:
        raise ValueError("The dataset is empty.")
    if TARGET not in data.columns:
        raise ValueError(f"Required target column '{TARGET}' is missing.")

    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.dropna(subset=[TARGET]).copy()
    if len(data) < 20:
        raise ValueError("At least 20 valid energy_kWh records are required.")
    return data


def add_timestamp_features(data: pd.DataFrame) -> pd.DataFrame:
    """Extract non-leaking calendar features from timestamp when present."""
    result = data.copy()
    if "timestamp" not in result.columns:
        return result
    timestamp = pd.to_datetime(result["timestamp"], errors="coerce")
    result["hour"] = timestamp.dt.hour
    result["day"] = timestamp.dt.day
    result["day_of_week"] = timestamp.dt.dayofweek
    result["month"] = timestamp.dt.month
    result["weekend"] = timestamp.dt.dayofweek.isin([5, 6]).astype(float)
    return result.drop(columns=["timestamp"])


def select_features(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Separate target, then remove known leakage and recommendation outputs."""
    cleaned = add_timestamp_features(data)
    y = cleaned[TARGET]

    # forecast_energy_kWh may derive directly from the target; never use it for training.
    # energy_state and allocation_recommendation are downstream decision labels.
    excluded = {TARGET, "forecast_energy_kWh", "energy_state", "allocation_recommendation"}
    X = cleaned.drop(columns=[name for name in excluded if name in cleaned.columns])
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [name for name in X.columns if name not in numeric]
    if not numeric and not categorical:
        raise ValueError("No usable input columns remain after leakage protection.")
    return X, y, numeric, categorical


def create_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        transformers.append(("numeric", numeric_steps, numeric))
    if categorical:
        transformers.append(("categorical", categorical_steps, categorical))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def regression_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    actual_values = actual.to_numpy(dtype=float)
    safe = actual_values != 0
    mape = float(np.mean(np.abs((actual_values[safe] - predicted[safe]) / actual_values[safe])) * 100) if safe.any() else 0.0
    return {
        "MAE": round(float(mean_absolute_error(actual_values, predicted)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(actual_values, predicted))), 4),
        "R2": round(float(r2_score(actual_values, predicted)), 4),
        "MAPE": round(mape, 4),
    }


def detect_anomalies(data: pd.DataFrame) -> pd.DataFrame:
    """Use an IQR upper fence to flag unusually high real energy consumption."""
    result = data.copy()
    q1, q3 = result[TARGET].quantile([0.25, 0.75])
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    critical_fence = upper_fence + iqr
    result["is_anomaly"] = result[TARGET] > upper_fence
    result["severity"] = np.select(
        [result[TARGET] > critical_fence, result[TARGET] > upper_fence],
        ["Critical", "Warning"],
        default="Normal",
    )
    baseline = pd.to_numeric(result.get("forecast_energy_kWh"), errors="coerce") if "forecast_energy_kWh" in result else pd.Series(np.nan, index=result.index)
    result["baseline_energy_kWh"] = baseline.fillna(result[TARGET].mean())
    result["deviation_pct"] = ((result[TARGET] - result["baseline_energy_kWh"]) / result["baseline_energy_kWh"].replace(0, np.nan) * 100).fillna(0)
    return result


def run_pipeline() -> dict[str, Any]:
    data = load_and_clean_data(DATA_PATH)
    X, y, numeric, categorical = select_features(data)

    # Reproducible 80/20 split, matching the project specification.
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regression": DecisionTreeRegressor(random_state=RANDOM_STATE, min_samples_leaf=5),
        "Random Forest Regression": RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_STATE, min_samples_leaf=3, n_jobs=-1
        ),
    }
    trained: dict[str, Pipeline] = {}
    comparison: list[dict[str, Any]] = []
    for name, model in candidates.items():
        pipeline = Pipeline([
            ("preprocess", create_preprocessor(numeric, categorical)),
            ("model", model),
        ])
        pipeline.fit(X_train, y_train)
        scores = regression_metrics(y_test, pipeline.predict(X_test))
        comparison.append({"Model": name, **scores})
        trained[name] = pipeline

    comparison.sort(key=lambda item: item["RMSE"])
    best_name = comparison[0]["Model"]
    best_model = trained[best_name]

    # Refit the selected model on every real observation before deployment.
    best_model.fit(X, y)
    full_predictions = best_model.predict(X)
    anomaly_table = detect_anomalies(data)
    anomaly_table["ml_predicted_energy_kWh"] = full_predictions

    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, ARTIFACT_DIR / "energywise_best_model.joblib")
    pd.DataFrame(comparison).to_csv(ARTIFACT_DIR / "model_comparison.csv", index=False)
    anomaly_table.to_csv(ARTIFACT_DIR / "energy_anomalies.csv", index=False)
    report = {
        "records": int(len(data)),
        "source_dataset": DATA_PATH.name,
        "target": TARGET,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "excluded_for_leakage_protection": ["energy_kWh", "forecast_energy_kWh", "energy_state", "allocation_recommendation"],
        "split": "80% train / 20% test; random_state=42",
        "models": comparison,
        "best_model": best_name,
        "anomaly_count": int(anomaly_table["is_anomaly"].sum()),
    }
    (ARTIFACT_DIR / "pipeline_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    try:
        output = run_pipeline()
        print(json.dumps(output, indent=2))
        print(f"\nSuccess. Outputs saved in: {ARTIFACT_DIR}")
    except Exception as error:
        print(f"Pipeline failed: {error}")
        raise
