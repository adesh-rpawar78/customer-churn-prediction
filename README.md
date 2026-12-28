<<<<<<< HEAD
# customer-churn-prediction
=======
# Telco Customer Churn Prediction

ML project that predicts telecom customer churn using the IBM Telco Customer Churn dataset.

It compares Logistic Regression, Random Forest, XGBoost, Soft Voting, and Stacking classifiers, logs runs to MLflow, saves predictions to SQLite, checks basic feature drift with PSI, and serves results via FastAPI, Streamlit, and Django.

## Stack

- Python, Pandas, NumPy, Scikit-learn, XGBoost, SHAP
- MLflow (experiment tracking)
- SQLAlchemy + SQLite (swap `DATABASE_URL` for Postgres)
- FastAPI (prediction API)
- Streamlit (dashboard)
- Django (portal with login/logout/register and admin)
- Docker / Docker Compose

## Layout

```
api/            FastAPI routes and schemas
dashboard/      Streamlit app
django_portal/  Django portal (auth, retention cases, prediction form)
src/            data, features, training, evaluation, SHAP, db, monitoring
tests/          pytest unit tests
data/           dataset CSV and SQLite files (created on run)
models/         trained model, metadata, plots (created on run)
```

## Setup and Run

```bash
cd customer-churn-prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, XGBoost needs `libomp`:

```bash
brew install libomp
```

Train models and run tests:

```bash
python -m src.train --fast    # drop --fast for wider tuning
pytest -v
```

The first training run downloads the IBM Telco CSV into `data/`. If you are offline, it generates synthetic data with the same columns so training still runs.

Start any of the apps:

```bash
# FastAPI (docs at http://localhost:8000/docs)
uvicorn api.main:app --reload --port 8000

# Streamlit (http://localhost:8501)
streamlit run dashboard/app.py

# MLflow UI (http://localhost:5000)
mlflow ui --backend-store-uri sqlite:///data/mlruns.db --port 5000

# Django portal (http://localhost:8080)
cd django_portal && python manage.py migrate && python manage.py runserver 8080
```

Or with Docker:

```bash
docker compose build api && docker compose up
```

## Sample API Call

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customerID": "CUST-9001",
    "tenure": 4,
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "PaymentMethod": "Electronic check",
    "OnlineSecurity": "No",
    "TechSupport": "No",
    "MonthlyCharges": 89.5,
    "TotalCharges": 358.0
  }'
```
>>>>>>> feature/customer-churn-prediction
