import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.config import REFERENCE_STATS_PATH
from src.database import get_prediction_feature_frame, get_risk_summary

MONITORED_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]


def save_reference_stats(
    X_train: pd.DataFrame,
    train_probs: np.ndarray,
    output_path: Path = REFERENCE_STATS_PATH,
) -> Dict[str, Any]:
    stats: Dict[str, Any] = {"features": {}, "prediction_mean": round(float(train_probs.mean()), 4)}

    for col in MONITORED_FEATURES:
        vals = pd.to_numeric(X_train[col], errors="coerce").dropna().values
        bins = np.unique(np.quantile(vals, np.linspace(0, 1, 11)))
        if len(bins) < 3:
            bins = np.linspace(vals.min(), vals.max() + 1e-6, 6)
        hist, _ = np.histogram(vals, bins=bins)
        pct = np.clip(hist / max(len(vals), 1), 1e-4, None)
        stats["features"][col] = {
            "mean": round(float(vals.mean()), 2),
            "std": round(float(vals.std()), 2),
            "bins": [float(b) for b in bins],
            "expected_pct": [float(p) for p in pct],
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(stats, indent=2))
    return stats


def compute_psi(expected_pct: np.ndarray, actual_values: np.ndarray, bins: np.ndarray) -> float:
    actual_hist, _ = np.histogram(actual_values, bins=bins)
    actual_pct = np.clip(actual_hist / max(len(actual_values), 1), 1e-4, None)
    expected = np.clip(expected_pct, 1e-4, None)
    return round(float(np.sum((actual_pct - expected) * np.log(actual_pct / expected))), 4)


def _psi_status(psi: float) -> str:
    if psi < 0.10:
        return "Stable"
    if psi < 0.25:
        return "Moderate Drift"
    return "Drift"


def get_monitoring_report(reference_path: Path = REFERENCE_STATS_PATH) -> Dict[str, Any]:
    summary = get_risk_summary()
    if not reference_path.exists():
        return {
            "status": "no_reference_stats",
            "message": "Train the model first.",
            "summary": summary,
            "feature_drift": {},
        }

    ref = json.loads(reference_path.read_text())
    recent = get_prediction_feature_frame(limit=500)
    if not recent or len(recent) < 10:
        return {
            "status": "not_enough_data",
            "message": "Log at least 10 predictions to check drift.",
            "reference_churn_rate": ref["prediction_mean"],
            "summary": summary,
            "feature_drift": {},
        }

    df = pd.DataFrame(recent)
    feature_drift = {}
    status = "Healthy"

    for col in MONITORED_FEATURES:
        f_ref = ref["features"][col]
        actual = pd.to_numeric(df[col], errors="coerce").dropna().values
        if len(actual) == 0:
            continue
        psi = compute_psi(np.array(f_ref["expected_pct"]), actual, np.array(f_ref["bins"]))
        label = _psi_status(psi)
        if label == "Drift":
            status = "Drift Detected"
        elif label == "Moderate Drift" and status == "Healthy":
            status = "Watch"

        feature_drift[col] = {
            "psi": psi,
            "status": label,
            "train_mean": f_ref["mean"],
            "live_mean": round(float(actual.mean()), 2),
        }

    live_mean = float(df["churn_probability"].mean())
    ref_mean = float(ref["prediction_mean"])
    return {
        "status": status,
        "reference_churn_rate": ref_mean,
        "live_avg_probability": round(live_mean, 4),
        "probability_shift": round(live_mean - ref_mean, 4),
        "samples_monitored": len(df),
        "summary": summary,
        "feature_drift": feature_drift,
    }
