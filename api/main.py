from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerFeatures,
    HealthResponse,
    PredictionResponse,
)
from src.config import BEST_MODEL_PATH
from src.database import get_latest_model_metrics, get_recent_predictions, get_risk_summary, init_db
from src.monitoring import get_monitoring_report
from src.predict import load_model_bundle, predict_batch, predict_customer

app = FastAPI(title="Telco Churn API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup() -> None:
    init_db()


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    if BEST_MODEL_PATH.exists():
        bundle = load_model_bundle()
        return HealthResponse(status="ok", model_loaded=True, model_name=bundle["metadata"].get("best_model"))
    return HealthResponse(status="ok", model_loaded=False, model_name=None)


@app.post("/predict", response_model=PredictionResponse)
def predict_single(customer: CustomerFeatures) -> PredictionResponse:
    try:
        res = predict_customer(customer.to_feature_dict(), customer_id=customer.customerID)
        return PredictionResponse(**res)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_many(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    try:
        records = [c.to_feature_dict() for c in payload.customers]
        ids = [c.customerID for c in payload.customers]
        results = predict_batch(records, customer_ids=ids)
        return BatchPredictionResponse(count=len(results), predictions=[PredictionResponse(**r) for r in results])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/explain")
def explain_customer(customer: CustomerFeatures):
    try:
        res = predict_customer(customer.to_feature_dict(), customer_id=customer.customerID, persist_to_db=False)
        return {
            "customer_id": res["customer_id"],
            "churn_probability": res["churn_probability"],
            "model_name": res["model_name"],
            "top_factors": res["top_factors"],
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/risk-summary")
def risk_summary():
    return get_risk_summary()


@app.get("/predictions")
def recent_predictions(limit: int = Query(default=50, ge=1, le=500)):
    return {"predictions": get_recent_predictions(limit=limit)}


@app.get("/metrics")
def model_metrics():
    return {"models": get_latest_model_metrics()}


@app.get("/monitoring")
def monitoring_report():
    return get_monitoring_report()
