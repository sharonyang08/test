from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from .train import (
    TrainArtifacts,
    TrainConfig,
    TrainedModel,
    evaluate_at_threshold,
    load_trained,
    predict_percent_churn,
    save_trained,
    train,
)


def _read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def cmd_train(args: argparse.Namespace) -> None:
    df = _read_csv(args.input)
    cfg = TrainConfig(
        label_col=args.label,
        id_cols=args.id_cols,
        test_size=args.test_size,
        random_state=args.random_state,
        threshold_strategy=args.threshold_strategy,
        fixed_threshold=args.fixed_threshold,
        n_splits_cv=args.cv if args.cv and args.cv > 1 else None,
    )
    trained, eval_metrics, cv_auc = train(df, cfg)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    model_path = str(Path(args.out_dir) / (args.model_name + ".joblib"))
    meta_path = str(Path(args.out_dir) / (args.model_name + "_meta.joblib"))
    save_trained(trained, model_path, metadata_path=meta_path)

    report = {
        "metrics": eval_metrics,
        "cv_auc": cv_auc,
        "threshold": trained.threshold,
        "label_col": trained.label_col,
        "numeric_cols": trained.numeric_cols,
        "categorical_cols": trained.categorical_cols,
    }
    with open(Path(args.out_dir) / (args.model_name + "_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"Model saved to: {model_path}")


def cmd_predict(args: argparse.Namespace) -> None:
    trained = load_trained(args.model)
    df = _read_csv(args.input)

    percent, proba, pred_df = predict_percent_churn(trained, df, id_cols=args.id_cols)

    print(json.dumps({
        "percent_predicted_churn": percent,
        "threshold": trained.threshold,
    }, indent=2))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if pred_df is None:
            pred_df = pd.DataFrame({"churn_probability": proba})
        pred_df.to_csv(out_path, index=False)
        print(f"Predictions written to: {out_path}")


def cmd_demo(args: argparse.Namespace) -> None:
    # Synthetic binary classification dataset
    X, y = make_classification(
        n_samples=args.n_samples,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        n_repeated=0,
        n_classes=2,
        flip_y=0.02,
        class_sep=1.0,
        weights=[0.7, 0.3],
        random_state=args.random_state,
    )
    # Create a mixed-type DataFrame
    df = pd.DataFrame(X, columns=[f"num_{i}" for i in range(10)])
    # Create a few synthetic categorical columns by binning
    df["cat_region"] = pd.cut(df["num_0"], bins=4, labels=["N", "S", "E", "W"]).astype(str)
    df["cat_plan"] = pd.cut(df["num_1"], bins=3, labels=["basic", "plus", "pro"]).astype(str)
    df["churn"] = y

    cfg = TrainConfig(
        label_col="churn",
        id_cols=None,
        test_size=args.test_size,
        random_state=args.random_state,
        threshold_strategy=args.threshold_strategy,
        fixed_threshold=args.fixed_threshold,
        n_splits_cv=args.cv if args.cv and args.cv > 1 else None,
    )
    trained, eval_metrics, cv_auc = train(df, cfg)

    print("Evaluation on synthetic holdout:")
    print(json.dumps({**eval_metrics, "cv_auc": cv_auc, "threshold": trained.threshold}, indent=2))

    percent, _proba, _pred_df = predict_percent_churn(trained, df, id_cols=None)
    print(json.dumps({"percent_predicted_churn_on_full": percent}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="churn", description="Churn modeling CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    # train
    t = sub.add_parser("train", help="Train a new churn model on CSV data")
    t.add_argument("--input", required=True, help="Path to training CSV")
    t.add_argument("--label", default="churn", help="Label column name")
    t.add_argument("--id-cols", nargs="*", default=None, help="ID columns to exclude from features and include in outputs")
    t.add_argument("--out-dir", default="artifacts", help="Directory to save model and reports")
    t.add_argument("--model-name", default="churn_model", help="Base name for saved artifacts")
    t.add_argument("--test-size", type=float, default=0.2)
    t.add_argument("--random-state", type=int, default=42)
    t.add_argument("--threshold-strategy", choices=["youden", "f1", "fixed"], default="youden")
    t.add_argument("--fixed-threshold", type=float, default=None)
    t.add_argument("--cv", type=int, default=None, help="If provided (>1), compute CV AUC with N splits")
    t.set_defaults(func=cmd_train)

    # predict
    p2 = sub.add_parser("predict", help="Predict churn probabilities and percent")
    p2.add_argument("--model", required=True, help="Path to saved model (.joblib)")
    p2.add_argument("--input", required=True, help="Path to CSV for scoring")
    p2.add_argument("--id-cols", nargs="*", default=None, help="Optional ID columns to include in output")
    p2.add_argument("--output", default=None, help="Optional path to write predictions CSV")
    p2.set_defaults(func=cmd_predict)

    # demo
    d = sub.add_parser("demo", help="Run a synthetic data demo end-to-end")
    d.add_argument("--n-samples", type=int, default=5000)
    d.add_argument("--test-size", type=float, default=0.2)
    d.add_argument("--random-state", type=int, default=42)
    d.add_argument("--threshold-strategy", choices=["youden", "f1", "fixed"], default="youden")
    d.add_argument("--fixed-threshold", type=float, default=None)
    d.add_argument("--cv", type=int, default=None)
    d.set_defaults(func=cmd_demo)

    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
