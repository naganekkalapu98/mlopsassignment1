import os
import pandas as pd
from ucimlrepo import fetch_ucirepo


def download_and_save_data(output_path="data/raw/heart_disease.csv"):
    """Fetches the Heart Disease dataset from UCI and saves it."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # fetch dataset
    heart_disease = fetch_ucirepo(id=45)

    # data (as pandas dataframes)
    X = heart_disease.data.features
    y = heart_disease.data.targets

    # Combine into a single dataframe
    df = pd.concat([X, y], axis=1)

    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"Data downloaded and saved to {output_path}")
    return df


def clean_and_preprocess(
    input_path="data/raw/heart_disease.csv",
    output_path="data/processed/cleaned_heart_disease.csv",
):
    """Cleans and preprocesses the dataset."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.read_csv(input_path)

    # Handle missing values (in this dataset, usually '?' or NaNs in 'ca' and 'thal')
    # For UCI repo data, sometimes missing values are represented differently.
    df = df.dropna()

    # Target variable 'num' in UCI is 0 (no disease) and 1,2,3,4 (presence).
    # Convert to binary target: 0 (absence) and 1 (presence)
    if "num" in df.columns:
        df["target"] = df["num"].apply(lambda x: 1 if x > 0 else 0)
        df = df.drop("num", axis=1)

    # Ensure numerical columns are of correct type
    numeric_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop any new NaNs introduced
    df = df.dropna()

    df.to_csv(output_path, index=False)
    print(f"Cleaned data saved to {output_path}")
    return df


if __name__ == "__main__":
    download_and_save_data()
    clean_and_preprocess()
