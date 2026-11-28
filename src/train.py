
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_log_error


# ------------------------------------------
# 1. PROJECT SETTINGS
# ------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_DIR / "data" / "train.csv"
MODELS_DIR = PROJECT_DIR / "models"

FEATURES = [
    "store_nbr",
    "family_code",
    "onpromotion",
    "day_of_week",
    "day",
    "month",
    "year",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28"
]


# ------------------------------------------
# 2. FEATURE ENGINEERING
# ------------------------------------------

def add_date_features(data):

    data = data.copy()

    data["day_of_week"] = data["date"].dt.day_of_week
    data["day"] = data["date"].dt.day
    data["month"] = data["date"].dt.month
    data["year"] = data["date"].dt.year

    return data


def add_history_features(data):

    data = data.copy()

    group = data.groupby(
        ["store_nbr", "family"],
        sort=False
    )["sales"]

    data["lag_7"] = group.shift(7)
    data["lag_14"] = group.shift(14)
    data["lag_28"] = group.shift(28)

    data["rolling_mean_7"] = (
        data.groupby(["store_nbr", "family"])["sales"]
        .transform(lambda x: x.shift(1).rolling(7).mean())
    )

    data["rolling_mean_28"] = (
        data.groupby(["store_nbr", "family"])["sales"]
        .transform(lambda x: x.shift(1).rolling(28).mean())
    )

    return data


# ------------------------------------------
# 3. MAIN TRAINING FUNCTION
# ------------------------------------------

def train_model(version, cutoff=None):

    print("Loading dataset...")

    df = pd.read_csv(DATA_FILE)

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values(
        ["store_nbr", "family", "date"]
    ).reset_index(drop=True)

    print("Dataset loaded:", len(df), "rows")

    # Create fixed family encoding.

    families = sorted(df["family"].unique())

    family_to_code = {
        family: code
        for code, family in enumerate(families)
    }

    df["family_code"] = df["family"].map(family_to_code)

    # --------------------------------------
    # 4. CHRONOLOGICAL VALIDATION SPLIT
    # --------------------------------------

    dates = sorted(df["date"].unique())

    # If a cutoff date is provided, use it for training.
    if cutoff is not None:

        cutoff_date = pd.to_datetime(cutoff)

        if cutoff_date not in dates:
            raise ValueError(
                f"Cutoff date {cutoff} is not present in the dataset."
            )

        train_dates = [
            date for date in dates if date <= cutoff_date
        ]

        validation_dates = [
            date for date in dates if date > cutoff_date
        ][:16]

        if len(validation_dates) != 16:
            raise ValueError(
                "There must be 16 dates after the cutoff for validation."
            )

    else:
        # Original behaviour: use the final 16 dates.
        validation_dates = dates[-16:]
        train_dates = [
            date for date in dates if date < validation_dates[0]
        ]

    first_validation_date = validation_dates[0]

    train = df[
        df["date"].isin(train_dates)
    ].copy()

    valid = df[
        df["date"].isin(validation_dates)
    ].copy()

    print("Training dates:", train["date"].nunique())
    print("Training cutoff:", train["date"].max().date())
    print("Validation dates:", valid["date"].nunique())
    print(
        "Validation period:",
        valid["date"].min().date(),
        "to",
        valid["date"].max().date()
    )

    first_validation_date = validation_dates[0]

    train = df[
        df["date"] < first_validation_date
    ].copy()

    valid = df[
        df["date"].isin(validation_dates)
    ].copy()

    print("Training dates:", train["date"].nunique())
    print("Validation dates:", valid["date"].nunique())

    # --------------------------------------
    # 5. CREATE TRAINING FEATURES
    # --------------------------------------

    print("Creating training features...")

    train = add_history_features(train)
    train = add_date_features(train)

    train = train.dropna(subset=FEATURES)

    X_train = train[FEATURES]

    y_train = np.log1p(train["sales"])

    print("Training rows:", len(X_train))

    # --------------------------------------
    # 6. TRAIN LIGHTGBM
    # --------------------------------------

    model = LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=8,
        num_leaves=31,
        random_state=42,
        verbosity=-1,
        n_jobs=2
    )

    print("Training LightGBM...")

    model.fit(X_train, y_train)

    print("Training completed!")

    # --------------------------------------
    # 7. PREPARE TRAINING HISTORY
    # --------------------------------------

    history = {
        (row.date, row.store_nbr, row.family): row.sales
        for row in df[
            df["date"] < first_validation_date
        ].itertuples()
    }

    predictions = {}

    valid = valid.sort_values(
        ["date", "store_nbr", "family"]
    ).copy()

    predicted_sales = []

    # --------------------------------------
    # 8. RECURSIVE VALIDATION
    # --------------------------------------

    print("Generating validation predictions...")

    for row in valid.itertuples():

        def get_previous_sales(days):

            key = (
                row.date - pd.Timedelta(days=days),
                row.store_nbr,
                row.family
            )

            return history.get(
                key,
                predictions.get(key, 0)
            )

        lag_7 = get_previous_sales(7)
        lag_14 = get_previous_sales(14)
        lag_28 = get_previous_sales(28)

        recent_7 = [
            get_previous_sales(i)
            for i in range(1, 8)
        ]

        recent_28 = [
            get_previous_sales(i)
            for i in range(1, 29)
        ]

        input_row = pd.DataFrame([{

            "store_nbr": row.store_nbr,
            "family_code": family_to_code[row.family],
            "onpromotion": row.onpromotion,
            "day_of_week": row.date.day_of_week,
            "day": row.date.day,
            "month": row.date.month,
            "year": row.date.year,
            "lag_7": lag_7,
            "lag_14": lag_14,
            "lag_28": lag_28,
            "rolling_mean_7": np.mean(recent_7),
            "rolling_mean_28": np.mean(recent_28)

        }])

        prediction = model.predict(input_row[FEATURES])[0]

        prediction = max(0, np.expm1(prediction))

        current_key = (
            row.date,
            row.store_nbr,
            row.family
        )

        predictions[current_key] = prediction

        predicted_sales.append(prediction)

    # --------------------------------------
    # 9. EVALUATION
    # --------------------------------------

    actual = valid["sales"].to_numpy()
    predicted = np.array(predicted_sales)

    rmsle = np.sqrt(
        mean_squared_log_error(
            actual.clip(min=0),
            predicted.clip(min=0)
        )
    )

    top_10 = (
        train.groupby("family")["sales"]
        .sum()
        .nlargest(10)
        .index
    )

    mask = valid["family"].isin(top_10).to_numpy()

    wape = (
        np.abs(actual[mask] - predicted[mask]).sum()
        / actual[mask].sum()
    ) * 100

    print("\nMODEL RESULTS")
    print("RMSLE:", round(rmsle, 4))
    print("Top 10 Family WAPE:", round(wape, 2), "%")

    # --------------------------------------
    # 10. SAVE MODEL ARTIFACT
    # --------------------------------------

    model_dir = MODELS_DIR / version

    model_dir.mkdir(parents=True, exist_ok=True)

    model.booster_.save_model(
        str(model_dir / "model.txt")
    )

    # Save feature importance.

    importance = pd.DataFrame({
        "feature": FEATURES,
        "importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "importance",
        ascending=False
    )

    importance.to_csv(
        model_dir / "feature_importance.csv",
        index=False
    )

    # Save validation predictions.

    valid["predicted_sales"] = predicted

    valid[[
        "date",
        "store_nbr",
        "family",
        "sales",
        "predicted_sales"
    ]].to_csv(
        model_dir / "validation_predictions.csv",
        index=False
    )

    # Save model information.

    metadata = {
        "model_version": version,
        "model_type": "LightGBM",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "training_cutoff_date": str(train["date"].max().date()),
        "validation_start_date": str(valid["date"].min().date()),
        "validation_end_date": str(valid["date"].max().date()),
        "validation_days": 16,
        "rmsle": float(rmsle),
        "top_10_family_wape": float(wape),
        "features": FEATURES,
        "family_to_code": family_to_code
    }

    with open(model_dir / "metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    print("\nModel saved successfully!")
    print("Model location:", model_dir)


# ------------------------------------------
# 11. COMMAND LINE ENTRY POINT
# ------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        default="model_v1",
        help="Name of the model version"
    )

    parser.add_argument(
        "--cutoff",
        default=None,
        help="Last date to include in training"
    )

    args = parser.parse_args()

    train_model(
        version=args.version,
        cutoff=args.cutoff
    )
