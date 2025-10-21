from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .preprocessing import build_preprocessor


@dataclass
class ModelConfig:
    model_type: str = "logreg"
    class_weight: Optional[str] = "balanced"
    C: float = 1.0
    max_iter: int = 1000
    random_state: int = 42
    scale_numeric: bool = True


def build_model(
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    config: Optional[ModelConfig] = None,
) -> Pipeline:
    """Build a modeling pipeline with preprocessing + classifier.

    Currently supports:
    - LogisticRegression (default)
    """
    config = config or ModelConfig()

    preprocessor = build_preprocessor(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        scale_numeric=config.scale_numeric,
    )

    if config.model_type == "logreg":
        clf = LogisticRegression(
            C=config.C,
            class_weight=config.class_weight,
            max_iter=config.max_iter,
            solver="saga",
            random_state=config.random_state,
            n_jobs=None,
        )
    else:
        raise ValueError(f"Unsupported model_type: {config.model_type}")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("clf", clf),
    ])
    return pipeline
