import logging
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import SHAP_SUMMARY_PATH
from src.features import get_feature_names

logger = logging.getLogger(__name__)


def _pick_tree_model(classifier: Any) -> Any:
    # For voting/stacking ensembles, explain with XGBoost (or RF) so API calls stay fast
    if type(classifier).__name__ in {"XGBClassifier", "RandomForestClassifier"}:
        return classifier
    if hasattr(classifier, "named_estimators_"):
        for key in ("xgb", "rf"):
            if key in classifier.named_estimators_:
                return classifier.named_estimators_[key]
    return classifier


def _class1_values(raw_values: Any, single: bool = False) -> np.ndarray:
    if isinstance(raw_values, list):
        arr = raw_values[1]
    elif getattr(raw_values, "ndim", 2) == 3:
        arr = raw_values[:, :, 1]
    else:
        arr = raw_values
    return arr[0] if single else arr


def generate_global_shap_summary(
    pipeline: Any,
    X_sample: pd.DataFrame,
    output_path: Path = SHAP_SUMMARY_PATH,
    max_rows: int = 400,
) -> Dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample = X_sample.sample(n=min(len(X_sample), max_rows), random_state=42)

    prep = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    X_mat = prep.transform(sample)
    names = get_feature_names(prep)

    target = _pick_tree_model(clf)
    if type(target).__name__ in {"XGBClassifier", "RandomForestClassifier"}:
        explainer = shap.TreeExplainer(target)
    else:
        explainer = shap.LinearExplainer(target, X_mat)

    vals = _class1_values(explainer.shap_values(X_mat))
    mean_abs = np.abs(vals).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:15]
    top_features = [{"feature": names[i], "mean_abs_shap": round(float(mean_abs[i]), 4)} for i in top_idx]

    plt.figure(figsize=(9, 6))
    shap.summary_plot(vals, features=X_mat, feature_names=names, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return {
        "explainer_model": type(target).__name__,
        "summary_plot": str(output_path),
        "top_features": top_features,
    }


def explain_single_prediction(pipeline: Any, customer_df: pd.DataFrame, top_k: int = 8) -> List[Dict[str, Any]]:
    prep = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    X_mat = prep.transform(customer_df)
    names = get_feature_names(prep)

    target = _pick_tree_model(clf)
    try:
        if type(target).__name__ in {"XGBClassifier", "RandomForestClassifier"}:
            explainer = shap.TreeExplainer(target)
        else:
            explainer = shap.LinearExplainer(target, np.zeros_like(X_mat))
        row = _class1_values(explainer.shap_values(X_mat), single=True)
    except Exception as exc:
        logger.warning("Could not compute SHAP values: %s", exc)
        return []

    order = np.argsort(np.abs(row))[::-1][:top_k]
    return [
        {
            "feature": names[i],
            "shap_value": round(float(row[i]), 4),
            "impact": "increases_churn" if row[i] > 0 else "reduces_churn",
        }
        for i in order
    ]
