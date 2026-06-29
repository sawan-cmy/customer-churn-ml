# Customer Churn Prediction ML App

A complete machine learning portfolio project for predicting telecom customer churn. It includes reproducible training, evaluation reports, a Flask prediction API, a Streamlit demo UI, Docker support, and tests.

## Project Highlights

- Trains a reusable scikit-learn pipeline with preprocessing and model steps together.
- Predicts churn from raw customer attributes through the same pipeline used at training time.
- Exposes predictions through both a Flask API and Streamlit UI.
- Saves metrics, reports, plots, processed data, and the trained model artifact.
- Includes pytest coverage for data loading, model prediction, and API behavior.

## Results

Current held-out test metrics:

| Metric | Score |
|---|---:|
| Accuracy | 0.765 |
| Precision | 0.542 |
| Recall | 0.749 |
| F1 | 0.629 |
| ROC-AUC | 0.842 |

Generated artifacts:

- `models/churn_pipeline.pkl`
- `reports/metrics.json`
- `reports/classification_report.json`
- `plots/confusion_matrix.png`
- `plots/roc_curve.png`
- `data/processed/churn_clean.csv`

## Tech Stack

- Python 3.12
- pandas, NumPy
- scikit-learn
- Flask
- Streamlit
- Matplotlib, Seaborn
- pytest
- Docker

## Dataset

The project uses the Telco customer churn dataset stored at `data/raw/churn.csv`.

- Rows: 7,043
- Columns: 21
- Target column: `Churn`
- Positive churn rate: about 26.5%

## Repository Structure

```text
api/                 Flask API endpoints
src/                 Data loading, preprocessing, training, evaluation, prediction
streamlit_app.py     Streamlit demo app
tests/               Automated tests
data/raw/            Source CSV dataset
data/processed/      Generated cleaned data
models/              Trained model pipeline
reports/             Metrics and classification reports
plots/               Evaluation charts
notebooks/           Exploratory notebooks
Dockerfile           API container build
requirements.txt     Python dependencies
```

## Local Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

For macOS/Linux:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

If VS Code or Pyrefly shows `Cannot find module streamlit`, select this project interpreter:

```text
./venv/Scripts/python.exe
```

This repo also includes `pyrefly.toml` and `.vscode/settings.json` so the editor can resolve packages from the local virtual environment.

## Train The Model

```bash
python -m src.train
```

This trains the model, saves the pipeline, writes metrics, creates plots, and refreshes processed data.

## Evaluate The Model

```bash
python -m src.evaluate
```

## Run The Flask API

```bash
python api/app.py
```

Open:

```text
http://localhost:5000/health
```

Example prediction request on Windows PowerShell:

```powershell
$body = @{
  gender = "Female"
  SeniorCitizen = 0
  Partner = "Yes"
  Dependents = "No"
  tenure = 1
  PhoneService = "No"
  MultipleLines = "No phone service"
  InternetService = "DSL"
  OnlineSecurity = "No"
  OnlineBackup = "Yes"
  DeviceProtection = "No"
  TechSupport = "No"
  StreamingTV = "No"
  StreamingMovies = "No"
  Contract = "Month-to-month"
  PaperlessBilling = "Yes"
  PaymentMethod = "Electronic check"
  MonthlyCharges = 29.85
  TotalCharges = 29.85
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:5000/predict" -Method Post -Body $body -ContentType "application/json"
```

Example response:

```json
{
  "churn_probability": 0.6661,
  "prediction": "Churn",
  "prediction_code": 1,
  "risk_label": "High"
}
```

## Run The Streamlit App

```bash
streamlit run streamlit_app.py
```

Open:

```text
http://localhost:8501
```

## Run Tests

```bash
pytest -q
```

Expected result:

```text
7 passed
```

## Docker API Deployment

Build and run locally:

```bash
docker build -t customer-churn-api .
docker run --rm -p 5000:5000 customer-churn-api
```

Then open:

```text
http://localhost:5000/health
```

## Deploy From GitHub

### 1. Push To GitHub

```bash
git init
git add .
git commit -m "Complete customer churn ML project"
git branch -M main
git remote add origin https://github.com/<your-username>/customer-churn-ml.git
git push -u origin main
```

Do not commit `venv/`, caches, logs, or local temp folders. They are already ignored in `.gitignore`.

### 2. Deploy Streamlit UI

Use Streamlit Community Cloud:

1. Push this repo to GitHub.
2. Go to Streamlit Community Cloud.
3. Create a new app from the GitHub repository.
4. Set the main file path to `streamlit_app.py`.
5. Deploy.

The app uses `requirements.txt`, `models/churn_pipeline.pkl`, and `reports/metrics.json` from the repository.

### 3. Deploy Flask API

Use a Docker-friendly host such as Render, Railway, Fly.io, or any VPS:

1. Create a new web service from this GitHub repository.
2. Select Docker deployment.
3. Use the included `Dockerfile`.
4. Expose port `5000`.
5. Health check path: `/health`.

The Docker container starts the API with Gunicorn:

```bash
gunicorn --bind 0.0.0.0:5000 api.app:app
```

## Notes For Recruiters

This project is designed to show practical ML engineering: clean preprocessing, model persistence, API inference, UI demo, testing, and deployment readiness. The model prioritizes recall because identifying likely churners is usually more valuable than missing at-risk customers.
