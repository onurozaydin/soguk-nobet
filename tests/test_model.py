from __future__ import annotations

from pathlib import Path

import pytest

from soguknobet.config import Settings
from soguknobet.data import generate_synthetic_shipments
from soguknobet.features import build_features
from soguknobet.model import load_bundle, save_bundle, split_by_shipment, train_and_evaluate


@pytest.fixture(scope="module")
def trained(settings: Settings):  # type: ignore[no-untyped-def]
    frame, _ = generate_synthetic_shipments(settings)
    features = build_features(frame, settings)
    return features, train_and_evaluate(features, settings)


def test_group_split_is_disjoint(settings: Settings, trained) -> None:  # type: ignore[no-untyped-def]
    features, _ = trained
    split = split_by_shipment(features, settings)
    assert not set(split.train) & set(split.validation)
    assert not set(split.train) & set(split.test)
    assert not set(split.validation) & set(split.test)


def test_model_beats_static_baseline(trained) -> None:  # type: ignore[no-untyped-def]
    _, (_, metrics) = trained
    assert metrics["model"]["f1"] > metrics["baseline"]["f1"]
    assert metrics["model"]["average_precision"] > metrics["baseline"]["average_precision"]
    assert metrics["split"]["groups_disjoint"] is True


def test_bundle_integrity(tmp_path: Path, trained) -> None:  # type: ignore[no-untyped-def]
    _, (pipeline, metrics) = trained
    save_bundle(pipeline, metrics, tmp_path)
    loaded, manifest = load_bundle(tmp_path)
    assert loaded.predict_proba is not None
    assert len(manifest["sha256"]) == 64
    (tmp_path / "model.joblib").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="integrity"):
        load_bundle(tmp_path)
