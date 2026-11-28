
import pandas as pd
import numpy as np

df = pd.read_csv("lightgbm_predictions.csv")

# Calculate absolute prediction error
df["absolute_error"] = abs(
    df["sales"] - df["predicted_sales"]
)

# Calculate percentage error
df["percentage_error"] = (
    df["absolute_error"] / (df["sales"] + 1)
) * 100

# 1. Dates with the highest total forecasting error
daily_error = (
    df.groupby("date")
    .agg(
        actual_sales=("sales", "sum"),
        absolute_error=("absolute_error", "sum")
    )
)

daily_error["WAPE"] = (
    daily_error["absolute_error"]
    / daily_error["actual_sales"]
) * 100

print("\nDATES WITH HIGHEST ERROR")
print(daily_error.sort_values(
    "WAPE", ascending=False
).head(5))

# 2. Product families with the highest forecasting error
family_error = (
    df.groupby("family")
    .agg(
        actual_sales=("sales", "sum"),
        absolute_error=("absolute_error", "sum")
    )
)

family_error["WAPE"] = (
    family_error["absolute_error"]
    / family_error["actual_sales"].replace(0, np.nan)
) * 100

print("\nFAMILIES WITH HIGHEST ERROR")
print(family_error.sort_values(
    "WAPE", ascending=False
).head(5))

# 3. Individual predictions with the largest absolute errors
print("\n10 LARGEST PREDICTION ERRORS")

print(
    df.sort_values(
        "absolute_error",
        ascending=False
    )[[
        "date",
        "store_nbr",
        "family",
        "sales",
        "predicted_sales",
        "absolute_error"
    ]].head(10).to_string(index=False)
)
