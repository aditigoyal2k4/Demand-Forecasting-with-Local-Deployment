
import pandas as pd
import numpy as np

from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_log_error


# ==========================================
# 1. LOAD DATA
# ==========================================

print("Loading dataset...")

df = pd.read_csv("data/train.csv")

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    ["store_nbr", "family", "date"]
).reset_index(drop=True)

print("Dataset loaded:", len(df), "rows")


# ==========================================
# 2. CREATE FAMILY ENCODING
# ==========================================

# Give every product family a fixed number.
# We create this mapping only once.

family_categories = sorted(df["family"].unique())

family_to_code = {
    family: code
    for code, family in enumerate(family_categories)
}

df["family_code"] = df["family"].map(family_to_code)


# ==========================================
# 3. TRAIN AND VALIDATION SPLIT
# ==========================================

dates = sorted(df["date"].unique())

validation_dates = dates[-16:]

first_validation_date = validation_dates[0]

train = df[
    df["date"] < first_validation_date
].copy()

valid = df[
    df["date"].isin(validation_dates)
].copy()

print("\nTraining dates:", train["date"].nunique())
print("Validation dates:", valid["date"].nunique())


# Find the top 10 families using training data only.

top_10_families = (
    train.groupby("family")["sales"]
    .sum()
    .nlargest(10)
    .index
)


# ==========================================
# 4. CREATE DATE FEATURES
# ==========================================

def add_date_features(data):

    data = data.copy()

    data["day_of_week"] = data["date"].dt.day_of_week
    data["day"] = data["date"].dt.day
    data["month"] = data["date"].dt.month
    data["year"] = data["date"].dt.year

    return data


# ==========================================
# 5. CREATE HISTORICAL FEATURES
# ==========================================

def add_history_features(data):

    data = data.copy()

    group = data.groupby(
        ["store_nbr", "family"],
        sort=False
    )["sales"]

    # Sales from previous days

    data["lag_7"] = group.shift(7)
    data["lag_14"] = group.shift(14)
    data["lag_28"] = group.shift(28)

    # Average sales from previous 7 days

    data["rolling_mean_7"] = (
        data.groupby(
            ["store_nbr", "family"],
            sort=False
        )["sales"]
        .transform(
            lambda x: x.shift(1).rolling(7).mean()
        )
    )

    # Average sales from previous 28 days

    data["rolling_mean_28"] = (
        data.groupby(
            ["store_nbr", "family"],
            sort=False
        )["sales"]
        .transform(
            lambda x: x.shift(1).rolling(28).mean()
        )
    )

    return data


# ==========================================
# 6. PREPARE TRAINING DATA
# ==========================================

print("\nCreating training features...")

train = add_history_features(train)

train = add_date_features(train)

# Keep rows where all historical features exist.

train = train.dropna(
    subset=[
        "lag_7",
        "lag_14",
        "lag_28",
        "rolling_mean_7",
        "rolling_mean_28"
    ]
)

# Features given to LightGBM

features = [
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

X_train = train[features]

# Log transformation helps with highly varying sales.

y_train = np.log1p(train["sales"])

print("Training rows:", len(X_train))


# ==========================================
# 7. TRAIN LIGHTGBM MODEL
# ==========================================

model = LGBMRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=8,
    num_leaves=31,
    random_state=42,
    verbosity=-1,
    n_jobs=2
)

print("\nTraining LightGBM model...")

model.fit(X_train, y_train)

print("Model training completed!")


# ==========================================
# 8. PREPARE HISTORICAL SALES
# ==========================================

# Only training sales are stored here.
# Actual validation sales are NOT included.

history = {
    (row.date, row.store_nbr, row.family): row.sales
    for row in df[
        df["date"] < first_validation_date
    ].itertuples()
}

# Stores predictions made for validation dates.

predictions = {}


# ==========================================
# 9. RECURSIVE VALIDATION PREDICTIONS
# ==========================================

print("\nGenerating validation predictions...")

valid = valid.sort_values(
    ["date", "store_nbr", "family"]
).copy()

predicted_sales = []

for row in valid.itertuples():

    # Get sales from previous 7, 14 and 28 days.

    previous_date_7 = row.date - pd.Timedelta(days=7)
    previous_date_14 = row.date - pd.Timedelta(days=14)
    previous_date_28 = row.date - pd.Timedelta(days=28)

    key_7 = (
        previous_date_7,
        row.store_nbr,
        row.family
    )

    key_14 = (
        previous_date_14,
        row.store_nbr,
        row.family
    )

    key_28 = (
        previous_date_28,
        row.store_nbr,
        row.family
    )

    # Use actual training sales if available.
    # Otherwise, use earlier predictions.

    lag_7 = history.get(
        key_7,
        predictions.get(key_7, 0)
    )

    lag_14 = history.get(
        key_14,
        predictions.get(key_14, 0)
    )

    lag_28 = history.get(
        key_28,
        predictions.get(key_28, 0)
    )

    # Calculate average sales over previous 7 days.

    recent_sales = []

    for i in range(1, 8):

        previous_date = row.date - pd.Timedelta(days=i)

        key = (
            previous_date,
            row.store_nbr,
            row.family
        )

        value = history.get(
            key,
            predictions.get(key, 0)
        )

        recent_sales.append(value)

    rolling_mean_7 = np.mean(recent_sales)

    # Calculate average sales over previous 28 days.

    recent_sales_28 = []

    for i in range(1, 29):

        previous_date = row.date - pd.Timedelta(days=i)

        key = (
            previous_date,
            row.store_nbr,
            row.family
        )

        value = history.get(
            key,
            predictions.get(key, 0)
        )

        recent_sales_28.append(value)

    rolling_mean_28 = np.mean(recent_sales_28)

    # Prepare one row of input features.

    features_row = pd.DataFrame([{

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

        "rolling_mean_7": rolling_mean_7,

        "rolling_mean_28": rolling_mean_28

    }])

    # Predict sales using LightGBM.

    prediction = model.predict(features_row)[0]

    # Convert prediction back from log scale.

    prediction = np.expm1(prediction)

    # Sales cannot be negative.

    prediction = max(0, prediction)

    # Save prediction for future validation dates.

    current_key = (
        row.date,
        row.store_nbr,
        row.family
    )

    predictions[current_key] = prediction

    predicted_sales.append(prediction)


# ==========================================
# 10. EVALUATE THE MODEL
# ==========================================

actual = valid["sales"].to_numpy()

predicted = np.array(predicted_sales)

# Calculate RMSLE.

rmsle = np.sqrt(
    mean_squared_log_error(
        actual.clip(min=0),
        predicted.clip(min=0)
    )
)

# Calculate WAPE for top 10 families.

top_mask = valid["family"].isin(
    top_10_families
).to_numpy()

actual_top = actual[top_mask]

predicted_top = predicted[top_mask]

wape = (
    np.abs(actual_top - predicted_top).sum()
    / actual_top.sum()
) * 100


# ==========================================
# 11. DISPLAY RESULTS
# ==========================================

print("\nLIGHTGBM RESULTS")
print("----------------")

print("RMSLE:", round(rmsle, 4))

print(
    "WAPE for top 10 families:",
    round(wape, 2),
    "%"
)


# ==========================================
# 12. SAVE PREDICTIONS
# ==========================================

valid["predicted_sales"] = predicted

valid[[
    "date",
    "store_nbr",
    "family",
    "sales",
    "predicted_sales"
]].to_csv(
    "lightgbm_predictions.csv",
    index=False
)

print("\nPredictions saved successfully!")


# ==========================================
# 13. FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({

    "Feature": features,

    "Importance": model.feature_importances_

})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print("------------------")

print(importance.to_string(index=False))

# Save feature importance.

importance.to_csv(
    "feature_importance.csv",
    index=False
)

print("\nFeature importance saved successfully!")
