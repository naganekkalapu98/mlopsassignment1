import pandas as pd
import numpy as np
import os
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)
import joblib


def load_data(data_path="data/processed/cleaned_heart_disease.csv"):
    df = pd.read_csv(data_path)
    X = df.drop("target", axis=1)
    y = df["target"]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, probs),
    }
    return metrics


def train_and_track():
    X_train, X_test, y_train, y_test = load_data()

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("Heart_Disease_Prediction")

    # Model 1: Logistic Regression
    with mlflow.start_run(run_name="Logistic_Regression"):
        lr_pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(random_state=42)),
            ]
        )

        lr_pipeline.fit(X_train, y_train)
        metrics = evaluate_model(lr_pipeline, X_test, y_test)

        mlflow.log_params(
            {"model_type": "LogisticRegression", "scaler": "StandardScaler"}
        )
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(lr_pipeline, "model")

        print(f"Logistic Regression Metrics: {metrics}")

    # Model 2: Random Forest
    with mlflow.start_run(run_name="Random_Forest"):
        rf_pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(n_estimators=100, random_state=42),
                ),
            ]
        )

        rf_pipeline.fit(X_train, y_train)
        metrics = evaluate_model(rf_pipeline, X_test, y_test)

        mlflow.log_params({"model_type": "RandomForest", "n_estimators": 100})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(rf_pipeline, "model")

        print(f"Random Forest Metrics: {metrics}")

        # We will save the Random Forest as our final model for serving
        os.makedirs("models", exist_ok=True)
        joblib.dump(rf_pipeline, "models/model.pkl")
        print("Saved Random Forest model to models/model.pkl")


if __name__ == "__main__":
    train_and_track()
