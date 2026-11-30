"""Train, compare, evaluate, and save the wine cultivar classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fitur import WINE_FEATURES, WineFeatureEngineer


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "kasus01_wine.csv"
MODEL_PATH = BASE_DIR / "models" / "model_kasus01.joblib"
RANDOM_STATE = 42


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Create independent preprocessing and classifier pipelines."""
    return {
        "LogisticRegression": Pipeline(
            steps=[
                ("feature_engineering", WineFeatureEngineer()),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(max_iter=2_000, random_state=RANDOM_STATE),
                ),
            ]
        ),
        "RandomForestClassifier": Pipeline(
            steps=[
                ("feature_engineering", WineFeatureEngineer()),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300, random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
    }


def compare_models(
    X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[dict[str, Pipeline], dict[str, dict[str, dict[str, Any]]]]:
    """Compare candidates with stratified cross-validation on training data."""
    candidates = build_candidate_pipelines()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results: dict[str, dict[str, dict[str, Any]]] = {}

    for model_name, pipeline in candidates.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
            n_jobs=1,
            return_train_score=False,
        )
        cv_results[model_name] = {}
        for metric in ("accuracy", "f1_macro"):
            fold_scores = scores[f"test_{metric}"]
            cv_results[model_name][metric] = {
                "fold_scores": [float(score) for score in fold_scores],
                "mean": float(fold_scores.mean()),
                "std": float(fold_scores.std()),
            }

    return candidates, cv_results


def calculate_feature_stats(X_train: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Calculate UI input bounds and defaults from training features only."""
    stats: dict[str, dict[str, float]] = {}
    for feature in X_train.columns:
        values = X_train[feature]
        stats[feature] = {
            "min": float(values.min()),
            "max": float(values.max()),
            "median": float(values.median()),
        }
    return stats


def calculate_test_metrics(
    y_test: pd.Series, y_pred: np.ndarray, target_classes: list[str]
) -> dict[str, Any]:
    """Calculate requested multiclass metrics from the single test prediction."""
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=target_classes, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            y_test, y_pred, labels=target_classes, average="weighted", zero_division=0
        )
    )

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_macro),
        "precision_weighted": float(precision_weighted),
        "recall_macro": float(recall_macro),
        "recall_weighted": float(recall_weighted),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "classification_report": classification_report(
            y_test,
            y_pred,
            labels=target_classes,
            target_names=target_classes,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_test, y_pred, labels=target_classes
        ).tolist(),
        "confusion_matrix_labels": target_classes,
    }


def print_cv_results(
    cv_results: dict[str, dict[str, dict[str, Any]]]
) -> None:
    """Print fold scores and summary statistics for every candidate."""
    print("Cross-validation results (training set only; 5 stratified folds)")
    for model_name, metrics in cv_results.items():
        print(f"\n{model_name}")
        for metric_name, result in metrics.items():
            fold_text = ", ".join(f"{score:.4f}" for score in result["fold_scores"])
            print(
                f"  {metric_name}: folds=[{fold_text}], "
                f"mean={result['mean']:.4f}, std={result['std']:.4f}"
            )


def main() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    missing_columns = set(WINE_FEATURES + ("kultivar",)) - set(data.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing_columns)}"
        )

    X = data.loc[:, list(WINE_FEATURES)]
    y = data["kultivar"]

    # Split raw data before any feature engineering or scaling.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    candidates, cv_results = compare_models(X_train, y_train)
    print_cv_results(cv_results)

    # Macro F1 is the primary selection score; accuracy breaks exact ties.
    model_name = max(
        cv_results,
        key=lambda name: (
            cv_results[name]["f1_macro"]["mean"],
            cv_results[name]["accuracy"]["mean"],
        ),
    )
    pipeline = candidates[model_name]
    pipeline.fit(X_train, y_train)

    # The held-out test set is predicted and evaluated only after model selection.
    y_pred = pipeline.predict(X_test)
    target_classes = sorted(y_train.unique().tolist())
    test_metrics = calculate_test_metrics(y_test, y_pred, target_classes)

    print(f"\nSelected model: {model_name}")
    print("\nTest metrics")
    for metric_name in (
        "accuracy",
        "precision_macro",
        "precision_weighted",
        "recall_macro",
        "recall_weighted",
        "f1_macro",
        "f1_weighted",
    ):
        print(f"  {metric_name}: {test_metrics[metric_name]:.4f}")
    print("\nClassification report")
    print(test_metrics["classification_report"])
    print("Confusion matrix (rows=true, columns=predicted)")
    print(test_metrics["confusion_matrix_labels"])
    for row in test_metrics["confusion_matrix"]:
        print(row)

    feature_stats = calculate_feature_stats(X_train)
    sample_presets = {
        label: {
            feature: float(value)
            for feature, value in X_train.loc[y_train.eq(label)].iloc[0].items()
        }
        for label in target_classes
    }
    artifact = {
        "pipeline": pipeline,
        "model_name": model_name,
        "feature_names": list(WINE_FEATURES),
        "target_classes": target_classes,
        "feature_stats": feature_stats,
        "sample_presets": sample_presets,
        "cv_results": cv_results,
        "test_metrics": test_metrics,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    print(f"\nSaved model artifact: {MODEL_PATH.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()