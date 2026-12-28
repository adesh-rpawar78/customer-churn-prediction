import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, SERVICE_COLS


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0.0)
        df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])

        if "SeniorCitizen" in df.columns:
            df["SeniorCitizen"] = (
                pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int).astype(str)
            )

        safe_tenure = df["tenure"].replace(0, 1)
        df["avg_monthly_charge"] = df["TotalCharges"] / safe_tenure

        safe_avg = df["avg_monthly_charge"].replace(0, 1)
        df["charge_ratio"] = np.clip(df["MonthlyCharges"] / safe_avg, 0.0, 5.0)

        present = [c for c in SERVICE_COLS if c in df.columns]
        df["num_services"] = sum((df[c] == "Yes").astype(int) for c in present)

        # Fiber customers without support/security churn more often
        df["has_fiber_no_support"] = (
            (df["InternetService"] == "Fiber optic")
            & (df["TechSupport"] == "No")
            & (df["OnlineSecurity"] == "No")
        ).astype(int)

        df["auto_payment"] = (
            df["PaymentMethod"].astype(str).str.contains("automatic", case=False, na=False)
        ).astype(int)

        df["tenure_group"] = pd.cut(
            df["tenure"],
            bins=[-1, 6, 12, 24, 48, 120],
            labels=["0-6m", "7-12m", "13-24m", "25-48m", "49+m"],
        ).astype(str)

        return df


def build_preprocessor() -> Pipeline:
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    ct = ColumnTransformer(
        [
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline([("feature_engineer", TelcoFeatureEngineer()), ("column_transformer", ct)])


def get_feature_names(preprocessor: Pipeline) -> list:
    ct = preprocessor.named_steps["column_transformer"]
    ohe = ct.named_transformers_["cat"].named_steps["encoder"]
    return list(NUMERIC_FEATURES) + ohe.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
