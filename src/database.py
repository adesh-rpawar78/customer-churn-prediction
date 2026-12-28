from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine, func
from sqlalchemy.orm import declarative_base, sessionmaker

from src.config import DATABASE_URL

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
Base = declarative_base()


class PredictionLog(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    customer_id = Column(String(64), index=True, nullable=False)
    tenure = Column(Float, nullable=True)
    monthly_charges = Column(Float, nullable=True)
    total_charges = Column(Float, nullable=True)
    contract = Column(String(64), nullable=True)
    internet_service = Column(String(64), nullable=True)
    payment_method = Column(String(64), nullable=True)
    churn_probability = Column(Float, nullable=False)
    prediction = Column(Integer, nullable=False)
    risk_tier = Column(String(16), index=True, nullable=False)
    model_name = Column(String(64), nullable=False)
    top_factors_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class ModelMetricLog(Base):
    __tablename__ = "model_metrics"

    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String(64), index=True, nullable=False)
    accuracy = Column(Float, nullable=False)
    precision = Column(Float, nullable=False)
    recall = Column(Float, nullable=False)
    f1 = Column(Float, nullable=False)
    roc_auc = Column(Float, nullable=False)
    pr_auc = Column(Float, nullable=False)
    is_best = Column(Integer, default=0, nullable=False)
    trained_at = Column(DateTime, default=datetime.utcnow, nullable=False)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def log_prediction(record: Dict[str, Any]) -> PredictionLog:
    init_db()
    with SessionLocal() as session:
        row = PredictionLog(**record)
        session.add(row)
        session.commit()
        session.refresh(row)
        return row


def log_model_metrics(metrics_rows: List[Dict[str, Any]]) -> None:
    init_db()
    with SessionLocal() as session:
        for row in metrics_rows:
            session.add(ModelMetricLog(**row))
        session.commit()


def get_recent_predictions(limit: int = 100) -> List[Dict[str, Any]]:
    init_db()
    with SessionLocal() as session:
        rows = (
            session.query(PredictionLog)
            .order_by(PredictionLog.created_at.desc(), PredictionLog.id.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "id": r.id,
                "customer_id": r.customer_id,
                "tenure": r.tenure,
                "monthly_charges": r.monthly_charges,
                "contract": r.contract,
                "internet_service": r.internet_service,
                "payment_method": r.payment_method,
                "churn_probability": round(r.churn_probability, 4),
                "prediction": r.prediction,
                "risk_tier": r.risk_tier,
                "model_name": r.model_name,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]


def get_risk_summary() -> Dict[str, Any]:
    init_db()
    with SessionLocal() as session:
        total = session.query(func.count(PredictionLog.id)).scalar() or 0
        avg_prob = session.query(func.avg(PredictionLog.churn_probability)).scalar() or 0.0
        tiers = dict(
            session.query(PredictionLog.risk_tier, func.count(PredictionLog.id))
            .group_by(PredictionLog.risk_tier)
            .all()
        )
        by_contract = (
            session.query(
                PredictionLog.contract,
                func.count(PredictionLog.id),
                func.avg(PredictionLog.churn_probability),
            )
            .group_by(PredictionLog.contract)
            .all()
        )
        return {
            "total_predictions": int(total),
            "avg_churn_probability": round(float(avg_prob), 4),
            "risk_tiers": {
                "High": int(tiers.get("High", 0)),
                "Medium": int(tiers.get("Medium", 0)),
                "Low": int(tiers.get("Low", 0)),
            },
            "by_contract": [
                {
                    "contract": c or "Unknown",
                    "count": int(cnt),
                    "avg_churn_probability": round(float(avg_p or 0.0), 4),
                }
                for c, cnt, avg_p in by_contract
            ],
        }


def get_latest_model_metrics() -> List[Dict[str, Any]]:
    init_db()
    with SessionLocal() as session:
        rows = (
            session.query(ModelMetricLog)
            .order_by(ModelMetricLog.trained_at.desc(), ModelMetricLog.id.desc())
            .limit(20)
            .all()
        )
        seen = set()
        results = []
        for r in rows:
            if r.model_name in seen:
                continue
            seen.add(r.model_name)
            results.append(
                {
                    "model_name": r.model_name,
                    "accuracy": r.accuracy,
                    "precision": r.precision,
                    "recall": r.recall,
                    "f1": r.f1,
                    "roc_auc": r.roc_auc,
                    "pr_auc": r.pr_auc,
                    "is_best": bool(r.is_best),
                    "trained_at": r.trained_at.isoformat(),
                }
            )
        return sorted(results, key=lambda x: x["roc_auc"], reverse=True)


def get_prediction_feature_frame(limit: int = 500) -> Optional[List[Dict[str, Any]]]:
    init_db()
    with SessionLocal() as session:
        rows = (
            session.query(
                PredictionLog.tenure,
                PredictionLog.monthly_charges,
                PredictionLog.total_charges,
                PredictionLog.churn_probability,
            )
            .order_by(PredictionLog.created_at.desc())
            .limit(limit)
            .all()
        )
        if not rows:
            return None
        return [
            {
                "tenure": r.tenure,
                "MonthlyCharges": r.monthly_charges,
                "TotalCharges": r.total_charges,
                "churn_probability": r.churn_probability,
            }
            for r in rows
        ]
