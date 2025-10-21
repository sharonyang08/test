from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def infer_feature_types(
    df: pd.DataFrame,
    label_col: str,
    id_cols: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[str]]:
    """Infer numeric and categorical feature columns.

    - Excludes label and id columns.
    - Treats bool and object/category as categorical.
    - Treats integer/float as numeric.
    """
    id_cols = list(id_cols or [])
    exclude_cols = set([label_col] + id_cols)

    numeric_cols: List[str] = []
    categorical_cols: List[str] = []

    for col, dtype in df.dtypes.items():
        if col in exclude_cols:
            continue
        if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    return numeric_cols, categorical_cols


def build_preprocessor(
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    numeric_impute_strategy: str = "median",
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Create a ColumnTransformer for numeric and categorical features.

    - Numeric: SimpleImputer(+ optional StandardScaler(with_mean=False) for sparse safety)
    - Categorical: SimpleImputer + OneHotEncoder(handle_unknown='ignore')
    """
    numeric_steps = [("imputer", SimpleImputer(strategy=numeric_impute_strategy))]
    if scale_numeric:
        numeric_steps.append("scaler", StandardScaler(with_mean=False))
    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            # Avoid specifying sparse/sparse_output for broader sklearn compatibility
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(numeric_cols)),
            ("cat", categorical_pipeline, list(categorical_cols)),
        ]
    )
    return preprocessor
