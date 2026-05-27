import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


def perform_eda(
    data_path="data/processed/cleaned_heart_disease.csv", output_dir="screenshots"
):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(data_path)

    # 1. Class Balance
    plt.figure(figsize=(6, 4))
    sns.countplot(x="target", data=df)
    plt.title("Class Balance (0 = No Disease, 1 = Disease)")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/class_balance.png")
    plt.close()

    # 2. Histograms for numerical features
    numeric_features = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    df[numeric_features].hist(figsize=(10, 8), bins=20)
    plt.suptitle("Histograms of Numerical Features")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/histograms.png")
    plt.close()

    # 3. Correlation Heatmap
    plt.figure(figsize=(12, 10))
    # Select only numeric columns for correlation matrix
    numeric_df = df.select_dtypes(include=["float64", "int64"])
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/correlation_heatmap.png")
    plt.close()

    print(f"EDA plots saved to {output_dir}")


if __name__ == "__main__":
    perform_eda()
