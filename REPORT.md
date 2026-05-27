# MLOps Experimental Learning Assignment: Heart Disease Prediction

## 1. Setup and Install Instructions
To set up the environment and run this project, follow these steps:
```bash
# Clone the repository
git clone <repository_url>
cd heart-disease-mlops

# Create and activate virtual environment
python -m venv venv
source venv/Scripts/activate  # On Windows

# Install dependencies
pip install -r requirements.txt

# Run the complete pipeline
python src/data_processor.py
python notebooks/eda.py
python src/train.py

# Run tests
pytest tests/

# Run the API server locally
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

## 2. EDA and Modelling Choices
**Exploratory Data Analysis (EDA):**
- Data was acquired using `ucimlrepo` directly from the UCI ML Repository.
- EDA involved checking class balance, plotting histograms of numerical features to understand distributions, and generating a correlation heatmap.
- Target class is well balanced. Some features like 'cp' (chest pain type) and 'thalach' (maximum heart rate) show correlation with the target.
- Visualizations are saved in the `screenshots/` directory.

**Modeling Choices:**
- **Data Preprocessing:** Standard scaling was applied using `sklearn.preprocessing.StandardScaler` to normalize numerical features.
- **Models:** Two models were evaluated:
  1. **Logistic Regression:** As a baseline interpretable model.
  2. **Random Forest Classifier:** A more complex ensemble model capable of capturing non-linear relationships.
- **Selection:** Both models performed well. Random Forest slightly outperformed Logistic Regression on metrics like accuracy and ROC-AUC during cross-validation runs, hence it was selected as the final model to serve.

## 3. Experiment Tracking Summary
- **MLflow** was utilized to track experiments.
- A local file-based tracking URI `file:./mlruns` was set up.
- For each model, we logged:
  - **Parameters:** Model type, scaling method, hyperparameters (e.g., `n_estimators` for Random Forest).
  - **Metrics:** Accuracy, Precision, Recall, and ROC-AUC.
  - **Artifacts:** The full `sklearn.pipeline.Pipeline` was logged and saved as an artifact.
- Finally, the chosen Random Forest model was serialized into `models/model.pkl` using `joblib` for API serving.

## 4. Architecture Diagram
```
[Data Source (UCI)] --> [data_processor.py] --> [Raw/Processed Data]
                                                      |
                                                      v
                                                 [train.py] <---> [MLflow Tracking]
                                                      |
                                                      v
                                              [models/model.pkl]
                                                      |
                                                      v
                                               [FastAPI App]
                                                      |
                                                      v
[GitHub Actions (CI/CD)] ---> Build Docker ---> [Docker Container]
                                                      |
                                                      v
                                           [Kubernetes Deployment]
                                            /                  \
                                   [Prometheus]             [Load Balancer]
                                   (Monitoring)             (Public Access)
```

## 5. CI/CD and Deployment Workflow Screenshots
- A GitHub actions pipeline is defined in `.github/workflows/mlops_pipeline.yml`. It performs:
  - Code Linting using `flake8`
  - Data Processing execution
  - Model Training
  - Pytest execution
  - Docker image building
  - Artifact preservation.
- Deployment manifests are present in `k8s/` containing Deployment and LoadBalancer Service definitions.
*(Note: As this is a local simulated assignment, screenshots of actual cloud deployments are substituted with local Docker and Pytest execution confirmations.)*

## 6. Link to Code Repository
The complete code structure is available locally in the `heart-disease-mlops` directory and follows standard GitHub repository structures.
