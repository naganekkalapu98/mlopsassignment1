# Heart Disease MLOps Pipeline

This repository contains an end-to-end MLOps pipeline for predicting heart disease using the UCI Heart Disease dataset.

## Project Structure
- `data/`: Raw and processed dataset.
- `notebooks/`: EDA and visualization scripts.
- `src/`: Data processing and model training scripts.
- `models/`: Saved model artifacts.
- `api/`: FastAPI model serving code.
- `tests/`: Unit tests.
- `k8s/`: Kubernetes deployment manifests.
- `.github/workflows/`: CI/CD pipeline definition.

## Setup Instructions
1. Clone the repository.
2. Create a virtual environment: `python -m venv venv`
3. Activate the environment: `source venv/Scripts/activate`
4. Install dependencies: `pip install -r requirements.txt`

## Running the Pipeline Locally
1. Download and preprocess data: `python src/data_processor.py`
2. Run EDA: `python notebooks/eda.py`
3. Train model with MLflow: `python src/train.py`
4. Run tests: `set PYTHONPATH=. && pytest tests/`
5. Start API locally: `uvicorn api.main:app --reload`
6. Access API at `http://127.0.0.0:8000/docs`

## Docker
Build the container: `docker build -t heart-disease-api:latest .`
Run the container: `docker run -p 8000:8000 heart-disease-api:latest`
