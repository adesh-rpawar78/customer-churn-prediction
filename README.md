# Telco Customer Churn Prediction

<img width="1600" height="851" alt="c" src="https://github.com/user-attachments/assets/cb41d04f-a1a9-44d8-9362-c2d61398b530" />


## Problem Statement

Telecom companies lose significant revenue when customers cancel their subscriptions (customer churn). Acquiring a new customer costs much more than retaining an existing one, yet businesses often only realize a customer is unhappy after they leave. Without a way to spot at-risk customers early and understand why they are leaving, retention teams cannot take timely action.

## Aim

Build an end-to-end machine learning system on the IBM Telco Customer Churn dataset (`7,043` rows, `26.5%` churn rate) that:

- Predicts each customer's churn probability using ensemble learning (Logistic Regression, Random Forest, XGBoost, Soft Voting, and Stacking)
- Groups customers into Low / Medium / High risk tiers with a suggested retention action
- Explains the key drivers behind each prediction using SHAP
- Tracks experiments in MLflow, logs predictions to SQL, and monitors feature drift with PSI
- Serves predictions via FastAPI, Streamlit, and a Django portal with login/logout authentication

## Stack

- Python, Pandas, NumPy, Scikit-learn, XGBoost, SHAP
- MLflow (experiment tracking)
- SQLAlchemy + SQLite (swap `DATABASE_URL` for Postgres)
- FastAPI (prediction API)
- Streamlit (dashboard)
- Django (portal with login/logout/register and admin)
- Docker / Docker Compose

## Results

Evaluated on the 20% stratified test split (`1,409` rows):

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| **SoftVoting** *(best)* | **0.8480** | 0.6617 | 0.6352 | 0.5926 | 0.6845 | 0.7913 |
| StackingClassifier | 0.8480 | 0.6592 | 0.6110 | 0.6625 | 0.5668 | 0.8084 |
| XGBoost | 0.8459 | 0.6588 | 0.5719 | 0.6585 | 0.5053 | 0.7991 |
| LogisticRegression | 0.8455 | 0.6537 | 0.6211 | 0.5068 | 0.8021 | 0.7402 |
| RandomForest | 0.8439 | 0.6565 | 0.6346 | 0.5285 | 0.7941 | 0.7573 |

### Top Churn Drivers (SHAP)

- `Contract_Month-to-month` (`0.635`)
- `tenure` (`0.425`)
- `OnlineSecurity_No` (`0.221`)
- `avg_monthly_charge` (`0.202`, engineered)
- `Contract_Two year` (`0.163`)
- `PaymentMethod_Electronic check` (`0.163`)
- `has_fiber_no_support` (`0.139`, engineered)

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


