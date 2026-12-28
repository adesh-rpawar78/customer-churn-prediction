import json
from functools import lru_cache
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd

from src.config import BEST_MODEL_PATH, MODEL_METADATA_PATH
from src.database import log_prediction
from src.evaluate import classify_risk_tier, recommended_action
from src.explain import explain_single_prediction


@lru_cache(maxsize=1)
def load_model_bundle() -> Dict[str, Any]:
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {BEST_MODEL_PATH}. Run python -m src.train first.")
    pipeline = joblib.load(BEST_MODEL_PATH)
    metadata = json.loads(MODEL_METADATA_PATH.read_text()) if MODEL_METADATA_PATH.exists() else {}
    return {"pipeline": pipeline, "metadata": metadata}


def clear_model_cache() -> None:
    load_model_bundle.cache_clear()


def predict_customer(
    customer_data: Dict[str, Any],
    customer_id: str = "CUST-ANON",
    include_shap: bool = True,
    persist_to_db: bool = True,
) -> Dict[str, Any]:
    bundle = load_model_bundle()
    pipeline = bundle["pipeline"]
    metadata = bundle["metadata"]
    model_name = metadata.get("best_model", "Ensemble")
    threshold = float(metadata.get("best_threshold", 0.5))

    df = pd.DataFrame([customer_data])
    probability = float(pipeline.predict_proba(df)[0, 1])
    prediction = int(probability >= threshold)
    risk_tier = classify_risk_tier(probability)
    factors = explain_single_prediction(pipeline, df, top_k=8) if include_shap else []

    if persist_to_db:
        log_prediction(
            {
                "customer_id": customer_id,
                "tenure": float(customer_data.get("tenure", 0.0)),
                "monthly_charges": float(customer_data.get("MonthlyCharges", 0.0)),
                "total_charges": float(customer_data.get("TotalCharges", 0.0)),
                "contract": str(customer_data.get("Contract", "")),
                "internet_service": str(customer_data.get("InternetService", "")),
                "payment_method": str(customer_data.get("PaymentMethod", "")),
                "churn_probability": round(probability, 4),
                "prediction": prediction,
                "risk_tier": risk_tier,
                "model_name": model_name,
                "top_factors_json": json.dumps(factors),
            }
        )

    return {
        "customer_id": customer_id,
        "churn_probability": round(probability, 4),
        "churn_prediction": "Yes" if prediction == 1 else "No",
        "risk_tier": risk_tier,
        "threshold_used": threshold,
        "recommended_action": recommended_action(risk_tier),
        "model_name": model_name,
        "top_factors": factors,
    }


def predict_batch(
    records: List[Dict[str, Any]],
    customer_ids: Optional[List[str]] = None,
    persist_to_db: bool = True,
) -> List[Dict[str, Any]]:
    outputs = []
    for i, rec in enumerate(records):
        cid = customer_ids[i] if customer_ids and i < len(customer_ids) else str(rec.get("customerID", f"BATCH-{i:04d}"))
        outputs.append(predict_customer(rec, customer_id=cid, include_shap=False, persist_to_db=persist_to_db))
    return outputs
