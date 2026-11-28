
import pandas as pd


def time_split(df, validation_days=16):

    # Convert date column into proper date format
    df["date"] = pd.to_datetime(df["date"])

    # Get all dates in sorted order
    dates = sorted(df["date"].unique())

    # Keep the final 16 dates for validation
    validation_dates = dates[-validation_days:]

    # Find the first validation date
    first_validation_date = validation_dates[0]

    # Everything before validation becomes training data
    train = df[df["date"] < first_validation_date].copy()

    # Final 16 days become validation data
    valid = df[df["date"].isin(validation_dates)].copy()

    return train, valid


if __name__ == "__main__":

    # Load our dataset
    df = pd.read_csv("data/train.csv")

    # Separate training and validation data
    train, valid = time_split(df, 16)

    print("\nVALIDATION RESULTS")
    print("------------------")

    print("Training rows:", len(train))
    print("Validation rows:", len(valid))

    print("Training dates:", train["date"].nunique())
    print("Validation dates:", valid["date"].nunique())

    print("Training starts:", train["date"].min())
    print("Training ends:", train["date"].max())

    print("Validation starts:", valid["date"].min())
    print("Validation ends:", valid["date"].max())

    # Check whether training and validation dates overlap
    overlap = set(train["date"]) & set(valid["date"])

    print("Overlapping dates:", len(overlap))

    # Make sure our split is correct
    assert len(overlap) == 0
    assert train["date"].max() < valid["date"].min()
    assert valid["date"].nunique() == 16

    print("\nAll validation checks passed!")
