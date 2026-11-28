
import json
import os
from pathlib import Path

import numpy as np
import lightgbm as lgb
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_VERSION = os.getenv("MODEL_VERSION", "model_v1")

MODEL_DIR = PROJECT_DIR / "models" / MODEL_VERSION


def load_model():

    model_path = MODEL_DIR / "model.txt"
    metadata_path = MODEL_DIR / "metadata.json"

    if not model_path.exists():
        raise FileNotFoundError("Trained model not found.")

    if not metadata_path.exists():
        raise FileNotFoundError("Model metadata not found.")

    # Load the saved LightGBM model.
    model = lgb.Booster(model_file=str(model_path))

    # Load model information.
    with open(metadata_path, "r") as file:
        metadata = json.load(file)

    return model, metadata


def predict_sales(
    model,
    metadata,
    date,
    store_nbr,
    family,
    onpromotion,
    previous_sales
):

    # Check product family.
    family_mapping = metadata["family_to_code"]

    if family not in family_mapping:
        raise ValueError("Unknown product family.")

    if len(previous_sales) != 28:
        raise ValueError("Exactly 28 previous sales values are required.")

    if any(value < 0 for value in previous_sales):
        raise ValueError("Previous sales cannot be negative.")

    date = pd.to_datetime(date)

    # Previous sales are ordered from oldest to newest.
    # Example: previous_sales[-1] is yesterday's sales.

    features = {
        "store_nbr": store_nbr,
        "family_code": family_mapping[family],
        "onpromotion": onpromotion,
        "day_of_week": date.day_of_week,
        "day": date.day,
        "month": date.month,
        "year": date.year,
        "lag_7": previous_sales[-7],
        "lag_14": previous_sales[-14],
        "lag_28": previous_sales[-28],
        "rolling_mean_7": np.mean(previous_sales[-7:]),
        "rolling_mean_28": np.mean(previous_sales)
    }

    # Keep the same feature order used during training.
    feature_names = metadata["features"]

    input_data = pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names
    )

    # Model predicts log-transformed sales.
    prediction = model.predict(input_data)[0]

    # Convert back to normal sales.
    prediction = np.expm1(prediction)

    return max(0.0, float(prediction))
