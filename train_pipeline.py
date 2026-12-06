"""Train and persist a price prediction pipeline from Yandex Object Storage."""
from __future__ import annotations

import os
import pickle
from contextlib import closing
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

BUCKET = os.getenv("S3_BUCKET", "mlops26-course-bucket")
S3_KEY = os.getenv("S3_KEY", "prepared/listings.csv")
ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
REGION = os.getenv("AWS_DEFAULT_REGION", "ru-central1")
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.pkl"))
TARGET = "price"
SPLIT_MONTHS = {"train": "2026-03", "validation": "2026-06", "test": "2026-09"}


def read_s3_csv(bucket: str = BUCKET, key: str = S3_KEY) -> pd.DataFrame:
    """Read a CSV object directly from S3 compatible storage using boto3."""
    client = boto3.client(
        "s3",
        endpoint_url=ENDPOINT_URL,
        region_name=REGION,
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    )
    with closing(client.get_object(Bucket=bucket, Key=key)["Body"]) as body:
        return pd.read_csv(body)


def prepare_data(frame: pd.DataFrame):
    """Separate target and remove identifiers/date fields that do not generalize."""
    if TARGET not in frame.columns:
        raise ValueError(f"Expected target column '{TARGET}'")
    cleaned = frame.loc[np.isfinite(frame[TARGET]) & (frame[TARGET] > 0)].copy()
    y = cleaned.pop(TARGET).astype(float)
    X = cleaned.drop(columns=[c for c in ("listing_id", "snapshot_date") if c in cleaned.columns])
    return X, y


def split_snapshot_rows(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Assign each listing to its earliest snapshot, retaining rows from that month only."""
    if frame["listing_id"].isna().any():
        raise ValueError("Missing listing_id prevents assignment to a single snapshot")
    frame = frame.drop_duplicates()
    months = pd.to_datetime(frame["snapshot_date"], errors="coerce").dt.to_period("M").astype(str)
    if set(months) != set(SPLIT_MONTHS.values()):
        raise ValueError(f"Expected March, June and September 2026, found {months.unique()}")
    first_month = months.groupby(frame["listing_id"]).transform("min")
    valid_price = np.isfinite(frame[TARGET]) & frame[TARGET].gt(0)

    splits = {}
    for name, month in SPLIT_MONTHS.items():
        rows = frame.loc[months.eq(month) & first_month.eq(month) & valid_price]
        if len(rows) < 2:
            raise ValueError(f"Expected at least two eligible rows for {name} ({month})")
        splits[name] = rows
    return splits


def split_by_snapshot(frame: pd.DataFrame):
    return {name: prepare_data(rows) for name, rows in split_snapshot_rows(frame).items()}


def build_pipeline(X: pd.DataFrame, encoding: str = "onehot") -> Pipeline:
    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()
    if encoding == "onehot":
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        categorical_indices = None
    elif encoding == "native":
        # The regressor treats these codes as categories. Unknown codes become missing.
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
        categorical_indices = list(range(len(categorical_features))) or None
    else:
        raise ValueError(f"Unknown categorical encoding: {encoding}")

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", encoder),
    ])
    preprocessor = ColumnTransformer([
        ("cat", categorical_transformer, categorical_features),
        ("num", numeric_transformer, numeric_features),
    ])
    return Pipeline([
        ("preprocess", preprocessor),
        ("model", HistGradientBoostingRegressor(
            max_iter=180, learning_rate=0.08, max_leaf_nodes=25,
            l2_regularization=1.0, random_state=42,
            categorical_features=categorical_indices, early_stopping=False,
        )),
    ])


def evaluate_model(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    predictions = model.predict(X)
    return {
        "mae": float(mean_absolute_error(y, predictions)),
        "rmse": float(mean_squared_error(y, predictions) ** 0.5),
        "r2": float(r2_score(y, predictions)),
    }


def fit_and_select(X_train, y_train, X_validation, y_validation):
    """Fit both candidates on March and choose the lowest June MAE."""
    models = {}
    validation_metrics = {}
    for encoding in ("onehot", "native"):
        model = build_pipeline(X_train, encoding)
        model.fit(X_train, y_train)
        models[encoding] = model
        validation_metrics[encoding] = evaluate_model(model, X_validation, y_validation)
    selected = min(validation_metrics, key=lambda encoding: validation_metrics[encoding]["mae"])
    return models[selected], selected, validation_metrics


def save_model(model: Pipeline, model_path: Path = MODEL_PATH) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as file:
        pickle.dump(model, file)


def train_and_save(frame: pd.DataFrame, model_path: Path = MODEL_PATH):
    splits = split_by_snapshot(frame)
    for name, (X, _) in splits.items():
        print(f"{name} ({SPLIT_MONTHS[name]}): {len(X):,} rows")
    model, selected, validation_metrics = fit_and_select(*splits["train"], *splits["validation"])
    for encoding, scores in validation_metrics.items():
        values = ", ".join(f"{key}={value:.3f}" for key, value in scores.items())
        print(f"Validation ({encoding}): {values}")
    print(f"Selected encoding: {selected}")
    X_test, y_test = splits["test"]
    metrics = evaluate_model(model, X_test, y_test)
    save_model(model, model_path)
    return model, metrics, X_test, y_test


def main():
    frame = read_s3_csv()
    print(f"Loaded {len(frame):,} rows from s3://{BUCKET}/{S3_KEY}")
    _, metrics, _, _ = train_and_save(frame)
    print("Test metrics:", ", ".join(f"{key}={value:.3f}" for key, value in metrics.items()))
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
