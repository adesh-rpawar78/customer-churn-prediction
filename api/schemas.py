from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    customerID: str = "CUST-1001"
    gender: str = "Female"
    SeniorCitizen: int = Field(default=0, ge=0, le=1)
    Partner: str = "No"
    Dependents: str = "No"
    tenure: float = Field(default=6, ge=0, le=120)
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "Yes"
    StreamingMovies: str = "No"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = Field(default=84.5, ge=0)
    TotalCharges: float = Field(default=507.0, ge=0)

    def to_feature_dict(self) -> Dict[str, Any]:
        return self.model_dump(exclude={"customerID"})


class ShapFactor(BaseModel):
    feature: str
    shap_value: float
    impact: str


class PredictionResponse(BaseModel):
    customer_id: str
    churn_probability: float
    churn_prediction: str
    risk_tier: str
    threshold_used: float
    recommended_action: str
    model_name: str
    top_factors: List[ShapFactor] = []


class BatchPredictionRequest(BaseModel):
    customers: List[CustomerFeatures]


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: List[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: Optional[str] = None
