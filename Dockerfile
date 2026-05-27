FROM python:3.10-slim

WORKDIR /app

# Copy requirements
COPY requirements.txt .

# Install dependencies (only what's needed for serving to keep image small)
# But here we just use the main requirements.txt for simplicity.
RUN pip install --no-cache-dir -r requirements.txt

# Copy model and API code
COPY models/model.pkl /app/models/model.pkl
COPY api/ /app/api/

# Set env variable for model path
ENV MODEL_PATH=/app/models/model.pkl
ENV PYTHONPATH=/app

# Expose port
EXPOSE 8000

# Run FastAPI
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
