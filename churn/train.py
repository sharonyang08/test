from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.model_selection import StratifiedKFold, train_test_split

from .model import ModelConfig, build_model
from .preprocessing import infer_feature_types


@dataclass
class TrainConfig:
    label_col: str = "churn"
    id_cols: Optional[Sequence[str]] = None
    test_size: float = 0.2
    random_state: int = 42
    model: ModelConfig = ModelConfig()
    threshold_strategy: str = "youden"  # one of: youden, f1, fixed
    fixed_threshold: Optional[float] = None
    n_splits_cv: Optional[int] = None  # if provided, compute CV AUC


@dataclass
class TrainArtifacts:
    pipeline_path: str
    metadata_path: str


@dataclass
class TrainedModel:
    pipeline: object
    threshold: float
    label_col: str
    id_cols: List[str]
    numeric_cols: List[str]
    categorical_cols: List[str]
    threshold_strategy: str


def prepare_xy(
    df: pd.DataFrame, label_col: str, id_cols: Optional[Sequence[str]]
) -> Tuple[pd.DataFrame, np.ndarray, List[str], List[str]]:
    id_cols = list(id_cols or [])
    numeric_cols, categorical_cols = infer_feature_types(df, label_col=label_col, id_cols=id_cols)
    feature_cols = numeric_cols + categorical_cols
    X = df[feature_cols].copy()
    y = df[label_col].astype(int).to_numpy()
    return X, y, numeric_cols, categorical_cols


def select_threshold(
    y_true: np.ndarray, y_proba: np.ndarray, strategy: str, fixed_threshold: Optional[float]
) -> float:
    if strategy == "fixed":
        if fixed_threshold is None:
            raise ValueError("fixed_threshold must be provided when strategy='fixed'")
        return float(fixed_threshold)

    if strategy == "youden":
        fpr, tpr, thresholds = metrics.roc_curve(y_true, y_proba)
        j_scores = tpr - fpr
        idx = int(np.argmax(j_scores))
        return float(thresholds[idx])

    if strategy == "f1":
        # Evaluate thresholds at unique probas
        thresholds = np.unique(y_proba)
        best_f1 = -1.0
        best_thr = 0.5
        for thr in thresholds:
            y_pred = (y_proba >= thr).astype(int)
            f1 = metrics.f1_score(y_true, y_pred)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = float(thr)
        return float(best_thr)

    raise ValueError(f"Unknown threshold strategy: {strategy}")


def evaluate_at_threshold(y_true: np.ndarray, y_proba: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "percent_predicted_churn": float(np.mean(y_pred) * 100.0),
        "accuracy": float(metrics.accuracy_score(y_true, y_pred)),
        "precision": float(metrics.precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(metrics.recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(metrics.f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(metrics.roc_auc_score(y_true, y_proba)),
        "pr_auc": float(metrics.average_precision_score(y_true, y_proba)),
        "brier": float(metrics.brier_score_loss(y_true, y_proba)),
    }


def train(
    df: pd.DataFrame, cfg: TrainConfig
) -> Tuple[TrainedModel, Dict[str, float], Optional[float]]:
    X, y, numeric_cols, categorical_cols = prepare_xy(df, cfg.label_col, cfg.id_cols)
    pipeline = build_model(numeric_cols, categorical_cols, cfg.model)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=cfg.test_size, stratify=y, random_state=cfg.random_state
    )

    pipeline.fit(X_train, y_train)

    y_val_proba = pipeline.predict_proba(X_val)[:, 1]
    threshold = select_threshold(y_val, y_val_proba, cfg.threshold_strategy, cfg.fixed_threshold)
    eval_metrics = evaluate_at_threshold(y_val, y_val_proba, threshold)

    cv_auc = None
    if cfg.n_splits_cv and cfg.n_splits_cv > 1:
        skf = StratifiedKFold(n_splits=cfg.n_splits_cv, shuffle=True, random_state=cfg.random_state)
        aucs: List[float] = []
        for tr_idx, te_idx in skf.split(X, y):
            X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
            y_tr, y_te = y[tr_idx], y[te_idx]
            fold_pipeline = build_model(numeric_cols, categorical_cols, cfg.model)
            fold_pipeline.fit(X_tr, y_tr)
            proba_te = fold_pipeline.predict_proba(X_te)[:, 1]
            aucs.append(metrics.roc_auc_score(y_te, proba_te))
        cv_auc = float(np.mean(aucs))

    trained = TrainedModel(
        pipeline=pipeline,
        threshold=float(threshold),
        label_col=cfg.label_col,
        id_cols=list(cfg.id_cols or []),
        numeric_cols=list(numeric_cols),
        categorical_cols=list(categorical_cols),
        threshold_strategy=cfg.threshold_strategy,
    )
    return trained, eval_metrics, cv_auc


def save_trained(model: TrainedModel, pipeline_path: str, metadata_path: Optional[str] = None) -> None:
    payload = {
        "pipeline": model.pipeline,
        "threshold": model.threshold,
        "label_col": model.label_col,
        "id_cols": model.id_cols,
        "numeric_cols": model.numeric_cols,
        "categorical_cols": model.categorical_cols,
        "threshold_strategy": model.threshold_strategy,
    }
    joblib.dump(payload, pipeline_path)
    if metadata_path:
        joblib.dump({k: v for k, v in payload.items() if k != "pipeline"}, metadata_path)


def load_trained(pipeline_path: str) -> TrainedModel:
    payload = joblib.load(pipeline_path)
    return TrainedModel(
        pipeline=payload["pipeline"],
        threshold=float(payload.get("threshold", 0.5)),
        label_col=payload.get("label_col", "churn"),
        id_cols=list(payload.get("id_cols", [])),
        numeric_cols=list(payload.get("numeric_cols", [])),
        categorical_cols=list(payload.get("categorical_cols", [])),
        threshold_strategy=payload.get("threshold_strategy", "youden"),
    )


def predict_percent_churn(
    trained: TrainedModel, df: pd.DataFrame, id_cols: Optional[Sequence[str]] = None
) -> Tuple[float, np.ndarray, Optional[pd.DataFrame]]:
    # Align columns: if trained has specific cols, subset/align
    feature_cols = trained.numeric_cols + trained.categorical_cols
    X = df[feature_cols].copy()
    proba = trained.pipeline.predict_proba(X)[:, 1]
    y_pred = (proba >= trained.threshold).astype(int)
    percent = float(np.mean(y_pred) * 100.0)

    # If an id column exists, return a predictions DataFrame
    pred_df = None
    if id_cols:
        id_cols = list(id_cols)
        cols = [c for c in id_cols if c in df.columns]
        if cols:
            pred_df = pd.DataFrame({**{c: df[c].values for c in cols}, "churn_probability": proba, "churn_prediction": y_pred})
        else:
            pred_df = pd.DataFrame({"churn_probability": proba, "churn_prediction": y_pred})
    return percent, proba, pred_df
