import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.train import add_history_features


def test_no_future_data_leakage():

    # Create 40 days of sample sales data
    dates = pd.date_range("2025-01-01", periods=40)

    df = pd.DataFrame({
        "date": dates,
        "store_nbr": 1,
        "family": "GROCERY I",
        "sales": range(100, 140)
    })

    # Choose a date to test
    target_date = dates[30]

    # Create another dataset with changed current and future sales
    changed_df = df.copy()

    changed_df.loc[
        changed_df["date"] >= target_date, "sales"
    ] += 10000

    # Generate features for both datasets
    original_features = add_history_features(df)
    changed_features = add_history_features(changed_df)

    # Get features for the same target date
    original_row = original_features[
        original_features["date"] == target_date
    ].iloc[0]

    changed_row = changed_features[
        changed_features["date"] == target_date
    ].iloc[0]

    # Past-sales features must remain unchanged
    feature_columns = [
        "lag_7",
        "lag_14",
        "lag_28",
        "rolling_mean_7",
        "rolling_mean_28"
    ]

    for feature in feature_columns:
        assert np.isclose(
            original_row[feature],
            changed_row[feature]
        ), f"Future data leakage found in {feature}"