import numpy as np

from src.config import NUMERIC_FEATURES
from src.data import clean_raw_data, generate_synthetic_telco_data
from src.evaluate import classify_risk_tier, evaluate_predictions, find_best_threshold
from src.features import TelcoFeatureEngineer, build_preprocessor, get_feature_names
from src.monitoring import compute_psi


def test_clean_data():
    raw = generate_synthetic_telco_data(n_rows=100)
    assert len(raw) == 100
    clean = clean_raw_data(raw)
    assert clean["TotalCharges"].isna().sum() == 0
    assert set(clean["Churn"].unique()).issubset({0, 1})


def test_feature_engineering():
    df = clean_raw_data(generate_synthetic_telco_data(n_rows=50))
    out = TelcoFeatureEngineer().fit_transform(df)
    for col in [
        "avg_monthly_charge",
        "charge_ratio",
        "num_services",
        "has_fiber_no_support",
        "auto_payment",
        "tenure_group",
    ]:
        assert col in out.columns


def test_preprocessor():
    df = clean_raw_data(generate_synthetic_telco_data(n_rows=80)).drop(columns=["customerID", "Churn"])
    prep = build_preprocessor()
    X = prep.fit_transform(df)
    names = get_feature_names(prep)
    assert X.shape == (80, len(names))
    assert not np.isnan(X).any()
    for col in NUMERIC_FEATURES:
        assert col in names


def test_metrics_and_risk():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.3, 0.7, 0.9])
    metrics = evaluate_predictions(y_true, y_prob)
    assert metrics["roc_auc"] == 1.0
    assert metrics["f1"] == 1.0

    best_t, best_f1 = find_best_threshold(y_true, y_prob)
    assert 0.25 <= best_t <= 0.75
    assert best_f1 == 1.0

    assert classify_risk_tier(0.8) == "High"
    assert classify_risk_tier(0.5) == "Medium"
    assert classify_risk_tier(0.1) == "Low"


def test_psi():
    expected = np.array([0.25, 0.25, 0.25, 0.25])
    bins = np.array([0.0, 25.0, 50.0, 75.0, 100.0])
    assert compute_psi(expected, np.array([10, 20, 30, 40, 60, 70, 80, 90]), bins) < 0.1
    assert compute_psi(expected, np.array([95, 96, 97, 98, 99, 99]), bins) > 0.25
