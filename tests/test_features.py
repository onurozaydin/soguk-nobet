from __future__ import annotations

from soguknobet.config import Settings
from soguknobet.data import generate_synthetic_shipments
from soguknobet.features import FEATURE_COLUMNS, build_features


def test_features_preserve_rows_and_groups(settings: Settings) -> None:
    frame, _ = generate_synthetic_shipments(settings)
    features = build_features(frame.head(480), settings)
    assert len(features) == 480
    assert set(FEATURE_COLUMNS).issubset(features.columns)
    assert features["shipment_id"].nunique() == 2


def test_rolling_features_do_not_cross_shipment_boundary(settings: Settings) -> None:
    frame, _ = generate_synthetic_shipments(settings)
    features = build_features(frame.head(480), settings)
    first_of_second = features.iloc[240]
    assert first_of_second["temp_delta"] != first_of_second["temp_delta"]  # NaN
    assert first_of_second["door_open_count_10"] in {0.0, 1.0}
