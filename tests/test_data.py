import os
import pandas as pd
import pytest
from src.train import load_data


def test_data_loading():
    # Use the processed data for testing if it exists
    data_path = "data/processed/cleaned_heart_disease.csv"
    if os.path.exists(data_path):
        X_train, X_test, y_train, y_test = load_data(data_path)
        assert len(X_train) > 0
        assert len(X_test) > 0
        assert len(y_train) == len(X_train)
        assert len(y_test) == len(X_test)
        # Check if target is binary
        assert set(pd.unique(y_train)).issubset({0, 1})
    else:
        pytest.skip("Data file not found. Run data_processor.py first.")
