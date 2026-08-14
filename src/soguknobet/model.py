from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from soguknobet.config import Settings
from soguknobet.features import FEATURE_COLUMNS


@dataclass(frozen=True)
class SplitGroups:
    train: list[str]
    validation: list[str]
    test: list[str]


@dataclass(frozen=True)
class Evaluation:
    average_precision: float
    roc_auc: float
    f1: float
    precision: float
    recall: float
    confusion_matrix: list[list[int]]


def split_by_shipment(frame: pd.DataFrame, settings: Settings) -> SplitGroups:
    groups = np.array(sorted(frame["shipment_id"].unique()))
    rng = np.random.default_rng(settings.seed)
    rng.shuffle(groups)
    test_size = round(len(groups) * float(settings.raw["model"]["test_fraction"]))
    val_size = round(len(groups) * float(settings.raw["model"]["validation_fraction"]))
    return SplitGroups(
        train=groups[: -(test_size + val_size)].tolist(),
        validation=groups[-(test_size + val_size) : -test_size].tolist(),
        test=groups[-test_size:].tolist(),
    )


def make_pipeline(settings: Settings) -> Pipeline:
    cfg = settings.raw["model"]
    preprocessing = ColumnTransformer(
        [("numeric", SimpleImputer(strategy="median", add_indicator=True), FEATURE_COLUMNS)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    classifier = ExtraTreesClassifier(
        n_estimators=int(cfg["n_estimators"]),
        max_depth=int(cfg["max_depth"]),
        min_samples_leaf=int(cfg["min_samples_leaf"]),
        class_weight="balanced",
        n_jobs=-1,
        random_state=settings.seed,
    )
    return Pipeline([("preprocess", preprocessing), ("classifier", classifier)])


def select_threshold(y_true: pd.Series[int], probabilities: np.ndarray, min_recall: float) -> float:
    best = (0.50, -1.0)
    for threshold in np.linspace(0.15, 0.85, 141):
        predicted = (probabilities >= threshold).astype(int)
        recall = recall_score(y_true, predicted, zero_division=0)
        score = f1_score(y_true, predicted, zero_division=0)
        if recall >= min_recall and score > best[1]:
            best = (float(threshold), float(score))
    return best[0]


def evaluate(y_true: pd.Series[int], probabilities: np.ndarray, threshold: float) -> Evaluation:
    predicted = (probabilities >= threshold).astype(int)
    return Evaluation(
        average_precision=float(average_precision_score(y_true, probabilities)),
        roc_auc=float(roc_auc_score(y_true, probabilities)),
        f1=float(f1_score(y_true, predicted, zero_division=0)),
        precision=float(precision_score(y_true, predicted, zero_division=0)),
        recall=float(recall_score(y_true, predicted, zero_division=0)),
        confusion_matrix=confusion_matrix(y_true, predicted, labels=[0, 1]).tolist(),
    )


def static_baseline(frame: pd.DataFrame, settings: Settings) -> np.ndarray:
    mins = {name: profile.min_c for name, profile in settings.profiles.items()}
    maxs = {name: profile.max_c for name, profile in settings.profiles.items()}
    lower = frame["product_profile"].map(mins)
    upper = frame["product_profile"].map(maxs)
    breach = (frame["temperature_c"] < lower) | (frame["temperature_c"] > upper)
    missing = frame["temperature_c"].isna()
    flatline = frame["flatline_length"] >= 5
    return (breach | missing | flatline).astype(int).to_numpy()


def train_and_evaluate(
    features: pd.DataFrame, settings: Settings
) -> tuple[Pipeline, dict[str, Any]]:
    split = split_by_shipment(features, settings)
    train = features[features["shipment_id"].isin(split.train)]
    validation = features[features["shipment_id"].isin(split.validation)]
    test = features[features["shipment_id"].isin(split.test)]
    pipeline = make_pipeline(settings)
    pipeline.fit(train[FEATURE_COLUMNS], train["is_incident"])
    validation_prob = pipeline.predict_proba(validation[FEATURE_COLUMNS])[:, 1]
    threshold = select_threshold(
        validation["is_incident"], validation_prob, float(settings.raw["model"]["min_recall"])
    )
    test_prob = pipeline.predict_proba(test[FEATURE_COLUMNS])[:, 1]
    model_eval = evaluate(test["is_incident"], test_prob, threshold)
    baseline_pred = static_baseline(test, settings)
    baseline_eval = evaluate(test["is_incident"], baseline_pred.astype(float), 0.5)
    slices: dict[str, dict[str, float | int]] = {}
    predicted = (test_prob >= threshold).astype(int)
    for incident in sorted(test["incident_type"].unique()):
        if incident == "none":
            continue
        mask = test["incident_type"].eq(incident)
        slices[incident] = {
            "rows": int(mask.sum()),
            "recall": float(
                recall_score(test.loc[mask, "is_incident"], predicted[mask], zero_division=0)
            ),
        }
    metrics: dict[str, Any] = {
        "threshold": threshold,
        "split": {
            "train_shipments": len(split.train),
            "validation_shipments": len(split.validation),
            "test_shipments": len(split.test),
            "train_rows": len(train),
            "validation_rows": len(validation),
            "test_rows": len(test),
            "groups_disjoint": not bool(
                set(split.train) & set(split.validation)
                or set(split.train) & set(split.test)
                or set(split.validation) & set(split.test)
            ),
        },
        "model": asdict(model_eval),
        "baseline": asdict(baseline_eval),
        "error_analysis": slices,
        "synthetic_data": True,
        "seed": settings.seed,
    }
    return pipeline, metrics


def save_bundle(pipeline: Pipeline, metrics: dict[str, Any], directory: str | Path) -> None:
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    model_path = target / "model.joblib"
    joblib.dump(pipeline, model_path)
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    manifest = {
        "model_file": model_path.name,
        "sha256": digest,
        "feature_columns": FEATURE_COLUMNS,
        "threshold": metrics["threshold"],
        "seed": metrics["seed"],
        "synthetic_data": True,
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (target / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def load_bundle(directory: str | Path) -> tuple[Pipeline, dict[str, Any]]:
    target = Path(directory)
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    model_path = target / str(manifest["model_file"])
    actual = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if actual != manifest["sha256"]:
        raise ValueError("Model integrity check failed")
    pipeline = joblib.load(model_path)
    if not isinstance(pipeline, Pipeline):
        raise TypeError("Loaded artifact is not an sklearn Pipeline")
    return pipeline, manifest
