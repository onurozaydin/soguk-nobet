from __future__ import annotations

import pandas as pd

from soguknobet.config import Settings
from soguknobet.data import generate_synthetic_shipments, validate_telemetry


def test_generation_is_reproducible(settings: Settings) -> None:
    first, summary = generate_synthetic_shipments(settings)
    second, _ = generate_synthetic_shipments(settings)
    pd.testing.assert_frame_equal(first.head(100), second.head(100))
    assert summary.rows == 43_200
    assert summary.shipments == 180


def test_generated_data_passes_quality_gate(settings: Settings) -> None:
    frame, _ = generate_synthetic_shipments(settings)
    assert validate_telemetry(frame) == []
    assert frame["temperature_c"].isna().any()
    assert set(frame["is_incident"].unique()) == {0, 1}


def test_quality_gate_catches_duplicates(settings: Settings) -> None:
    frame, _ = generate_synthetic_shipments(settings)
    duplicate = pd.concat([frame.head(1), frame.head(1)], ignore_index=True)
    assert "duplicate_shipment_timestamp" in validate_telemetry(duplicate)
