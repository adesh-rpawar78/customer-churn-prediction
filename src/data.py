import logging
from pathlib import Path
from typing import Optional
import urllib.request

import numpy as np
import pandas as pd

from src.config import ID_COL, RANDOM_STATE, RAW_DATA_PATH, TARGET_COL, TELCO_DATA_URL

logger = logging.getLogger(__name__)


def generate_synthetic_telco_data(n_rows: int = 2000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    # Offline fallback matching the IBM Telco CSV columns
    rng = np.random.default_rng(seed)

    tenure = rng.integers(1, 73, size=n_rows)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n_rows, p=[0.55, 0.21, 0.24])
    internet = rng.choice(["Fiber optic", "DSL", "No"], size=n_rows, p=[0.44, 0.34, 0.22])
    senior = rng.choice([0, 1], size=n_rows, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n_rows, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n_rows, p=[0.30, 0.70])
    phone = rng.choice(["Yes", "No"], size=n_rows, p=[0.90, 0.10])
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        size=n_rows,
        p=[0.34, 0.23, 0.22, 0.21],
    )
    paperless = rng.choice(["Yes", "No"], size=n_rows, p=[0.59, 0.41])

    def pick_service(p_yes: float) -> np.ndarray:
        vals = rng.choice(["Yes", "No"], size=n_rows, p=[p_yes, 1.0 - p_yes])
        return np.where(internet == "No", "No internet service", vals)

    multiple_lines = np.where(
        phone == "No", "No phone service", rng.choice(["Yes", "No"], size=n_rows, p=[0.47, 0.53])
    )
    online_sec = pick_service(0.36)
    online_bkp = pick_service(0.44)
    device_prot = pick_service(0.44)
    tech_support = pick_service(0.37)
    stream_tv = pick_service(0.49)
    stream_mov = pick_service(0.49)

    base = np.where(internet == "Fiber optic", 75.0, np.where(internet == "DSL", 45.0, 20.0))
    addons = (
        (online_sec == "Yes").astype(int)
        + (online_bkp == "Yes").astype(int)
        + (device_prot == "Yes").astype(int)
        + (tech_support == "Yes").astype(int)
        + (stream_tv == "Yes").astype(int)
        + (stream_mov == "Yes").astype(int)
    )
    monthly = np.round(np.clip(base + addons * 5.0 + rng.normal(0, 8, n_rows), 18.0, 119.0), 2)
    total = np.clip(np.round(monthly * tenure + rng.normal(0, 15, n_rows), 2), 0.0, None)

    logit = (
        -1.2
        + 1.35 * (contract == "Month-to-month").astype(float)
        - 0.90 * (contract == "Two year").astype(float)
        + 0.75 * (internet == "Fiber optic").astype(float)
        - 0.70 * (internet == "No").astype(float)
        + 0.55 * (payment == "Electronic check").astype(float)
        + 0.40 * (online_sec == "No").astype(float)
        + 0.35 * (tech_support == "No").astype(float)
        + 0.30 * senior.astype(float)
        + 0.25 * (paperless == "Yes").astype(float)
        - 0.042 * tenure
        + 0.012 * (monthly - 65.0)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = np.where(rng.random(n_rows) < prob, "Yes", "No")

    df = pd.DataFrame(
        {
            ID_COL: [f"SYN-{i:04d}" for i in range(n_rows)],
            "gender": rng.choice(["Male", "Female"], size=n_rows),
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_sec,
            "OnlineBackup": online_bkp,
            "DeviceProtection": device_prot,
            "TechSupport": tech_support,
            "StreamingTV": stream_tv,
            "StreamingMovies": stream_mov,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total.astype(str),
            TARGET_COL: churn,
        }
    )
    # Match the few blank TotalCharges rows present in the real CSV
    blank_idx = rng.choice(n_rows, size=max(1, int(n_rows * 0.002)), replace=False)
    df.loc[blank_idx, "TotalCharges"] = " "
    return df


def download_telco_data(dest_path: Path = RAW_DATA_PATH) -> bool:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(TELCO_DATA_URL, dest_path)
        logger.info("Downloaded dataset to %s", dest_path)
        return True
    except Exception as exc:
        logger.warning("Download failed: %s", exc)
        return False


def load_raw_data(path: Optional[Path] = None, allow_synthetic: bool = True) -> pd.DataFrame:
    data_path = Path(path) if path else RAW_DATA_PATH
    if not data_path.exists():
        if not download_telco_data(data_path):
            if not allow_synthetic:
                raise FileNotFoundError(f"Dataset not found at {data_path}")
            logger.warning("Using synthetic fallback data")
            return generate_synthetic_telco_data()
    return pd.read_csv(data_path)


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data["TotalCharges"] = data["TotalCharges"].fillna(data["MonthlyCharges"] * data["tenure"])
    if "SeniorCitizen" in data.columns:
        data["SeniorCitizen"] = (
            pd.to_numeric(data["SeniorCitizen"], errors="coerce").fillna(0).astype(int).astype(str)
        )
    if TARGET_COL in data.columns:
        data[TARGET_COL] = data[TARGET_COL].map({"Yes": 1, "No": 0}).fillna(data[TARGET_COL]).astype(int)
    return data
