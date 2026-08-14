from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from soguknobet.config import Settings, load_settings
from soguknobet.data import validate_telemetry
from soguknobet.features import FEATURE_COLUMNS, build_features
from soguknobet.model import load_bundle
from soguknobet.policy import apply_policy


class TriageService:
    def __init__(
        self,
        model_dir: str | Path = "models",
        config_path: str | Path = "configs/default.yml",
    ) -> None:
        self.settings: Settings = load_settings(config_path)
        self.pipeline: Pipeline
        self.pipeline, self.manifest = load_bundle(model_dir)

    def score(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        frame = pd.DataFrame.from_records(records)
        errors = validate_telemetry(frame)
        if errors:
            raise ValueError("; ".join(errors))
        features = build_features(frame, self.settings)
        probabilities = self.pipeline.predict_proba(features[FEATURE_COLUMNS])[:, 1]
        decisions = apply_policy(features, probabilities, self.settings)
        latest = []
        for shipment_id in features["shipment_id"].unique():
            indexes = features.index[features["shipment_id"].eq(shipment_id)]
            latest.append(asdict(decisions[int(indexes[-1])]))
        return {
            "model_sha256": self.manifest["sha256"],
            "synthetic_training_data": True,
            "shipments_scored": len(latest),
            "decisions": latest,
            "disclaimer": (
                "Decision support only; not a regulatory release or product-safety decision."
            ),
        }
