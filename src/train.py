import argparse
import json
import logging
from typing import Any, Dict, List, Tuple

import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    BEST_MODEL_PATH,
    ID_COL,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_METADATA_PATH,
    RANDOM_STATE,
    SHAP_SUMMARY_PATH,
    TARGET_COL,
    TEST_SIZE,
)
from src.data import clean_raw_data, load_raw_data
from src.database import init_db, log_model_metrics
from src.evaluate import evaluate_predictions, find_best_threshold, plot_roc_curves
from src.explain import generate_global_shap_summary
from src.features import build_preprocessor
from src.monitoring import save_reference_stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _models_and_grids(fast: bool = False) -> Tuple[Dict[str, Any], Dict[str, Dict]]:
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    if fast:
        grids = {
            "LogisticRegression": {"classifier__C": [0.1, 1.0]},
            "RandomForest": {
                "classifier__n_estimators": [120, 200],
                "classifier__max_depth": [6, 10],
            },
            "XGBoost": {
                "classifier__max_depth": [3, 4],
                "classifier__learning_rate": [0.05, 0.1],
            },
        }
    else:
        grids = {
            "LogisticRegression": {"classifier__C": [0.01, 0.1, 0.5, 1.0, 5.0]},
            "RandomForest": {
                "classifier__n_estimators": [150, 250, 350],
                "classifier__max_depth": [6, 10, 14, None],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
            },
            "XGBoost": {
                "classifier__n_estimators": [150, 250, 350],
                "classifier__max_depth": [3, 4, 5, 6],
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__subsample": [0.7, 0.8, 1.0],
                "classifier__colsample_bytree": [0.7, 0.8, 1.0],
            },
        }
    return models, grids


def run_training(fast: bool = False, n_iter: int = 6) -> Dict[str, Any]:
    logger.info("Loading dataset")
    df = clean_raw_data(load_raw_data(allow_synthetic=True))

    drop_cols = [c for c in [ID_COL, TARGET_COL] if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=3 if fast else 5, shuffle=True, random_state=RANDOM_STATE)
    base_models, param_grids = _models_and_grids(fast=fast)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    tuned = {}
    results: List[Dict[str, Any]] = []
    metric_keys = {"accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"}

    for name, estimator in base_models.items():
        logger.info("Tuning %s", name)
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("classifier", estimator)])
        search = RandomizedSearchCV(
            pipe,
            param_distributions=param_grids[name],
            n_iter=min(n_iter, 2) if fast else n_iter,
            scoring="roc_auc",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_
        tuned[name] = best_pipe.named_steps["classifier"]

        y_prob = best_pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, y_prob)
        best_thresh, best_f1 = find_best_threshold(y_test, y_prob)

        with mlflow.start_run(run_name=name):
            mlflow.log_params(search.best_params_)
            mlflow.log_metric("cv_roc_auc", round(float(search.best_score_), 4))
            mlflow.log_metrics({k: v for k, v in metrics.items() if k in metric_keys})
            mlflow.log_metric("optimal_threshold", best_thresh)
            mlflow.log_metric("optimal_f1", best_f1)
            mlflow.sklearn.log_model(best_pipe, artifact_path="model")

        logger.info("%s AUC=%.4f F1=%.4f", name, metrics["roc_auc"], metrics["f1"])
        results.append(
            {"name": name, "pipeline": best_pipe, "y_prob": y_prob, "metrics": metrics, "best_threshold": best_thresh}
        )

    members = [
        ("lr", tuned["LogisticRegression"]),
        ("rf", tuned["RandomForest"]),
        ("xgb", tuned["XGBoost"]),
    ]
    ensembles = {
        "SoftVoting": VotingClassifier(estimators=members, voting="soft", weights=[1, 2, 3], n_jobs=-1),
        "StackingClassifier": StackingClassifier(
            estimators=members,
            final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            cv=cv,
            n_jobs=-1,
        ),
    }

    for name, ensemble in ensembles.items():
        logger.info("Training %s", name)
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("classifier", ensemble)])
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, y_prob)
        best_thresh, best_f1 = find_best_threshold(y_test, y_prob)

        with mlflow.start_run(run_name=name):
            mlflow.log_param("members", "lr,rf,xgb")
            mlflow.log_metrics({k: v for k, v in metrics.items() if k in metric_keys})
            mlflow.log_metric("optimal_threshold", best_thresh)
            mlflow.log_metric("optimal_f1", best_f1)
            mlflow.sklearn.log_model(pipe, artifact_path="model")

        logger.info("%s AUC=%.4f F1=%.4f", name, metrics["roc_auc"], metrics["f1"])
        results.append(
            {"name": name, "pipeline": pipe, "y_prob": y_prob, "metrics": metrics, "best_threshold": best_thresh}
        )

    best = max(results, key=lambda r: r["metrics"]["roc_auc"])
    logger.info("Best model: %s (AUC=%.4f)", best["name"], best["metrics"]["roc_auc"])
    joblib.dump(best["pipeline"], BEST_MODEL_PATH)

    plot_roc_curves(results, y_test)
    shap_info = generate_global_shap_summary(best["pipeline"], X_test, output_path=SHAP_SUMMARY_PATH)
    save_reference_stats(X_train, best["pipeline"].predict_proba(X_train)[:, 1])

    init_db()
    sql_rows = []
    leaderboard = []
    for r in sorted(results, key=lambda x: x["metrics"]["roc_auc"], reverse=True):
        is_best = r["name"] == best["name"]
        m = r["metrics"]
        sql_rows.append(
            {
                "model_name": r["name"],
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "is_best": int(is_best),
            }
        )
        leaderboard.append(
            {"model_name": r["name"], "metrics": m, "best_threshold": r["best_threshold"], "is_best": is_best}
        )
    log_model_metrics(sql_rows)

    metadata = {
        "best_model": best["name"],
        "best_metrics": best["metrics"],
        "best_threshold": best["best_threshold"],
        "dataset_rows": int(len(df)),
        "churn_rate": round(float(y.mean()), 4),
        "leaderboard": leaderboard,
        "shap": shap_info,
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    logger.info("Saved model to %s", BEST_MODEL_PATH)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--n-iter", type=int, default=6)
    args = parser.parse_args()
    run_training(fast=args.fast, n_iter=args.n_iter)
