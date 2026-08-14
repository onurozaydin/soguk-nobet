from __future__ import annotations

import numpy as np
import pandas as pd

from soguknobet.config import Settings
from soguknobet.policy import apply_policy, population_stability_index


def test_population_stability_index_detects_shift() -> None:
    rng = np.random.default_rng(42)
    reference = rng.normal(0, 1, 1000)
    stable = rng.normal(0, 1, 1000)
    shifted = rng.normal(3, 1, 1000)
    assert population_stability_index(reference, stable) < 0.2
    assert population_stability_index(reference, shifted) > 0.2


def test_policy_exercises_all_operational_states(settings: Settings) -> None:
    frame = pd.DataFrame(
        [
            {
                "timestamp": f"2026-01-01T00:0{i}:00Z",
                "shipment_id": f"S-{i}",
                "product_profile": "chilled_food",
                "temperature_c": temperature,
                "temp_missing_10": missing,
                "flatline_length": flatline,
                "door_open_count_10": doors,
                "temp_slope_5": slope,
            }
            for i, (temperature, missing, flatline, doors, slope) in enumerate(
                [
                    (None, 0.8, 0, 0, 0.0),
                    (9.0, 0.0, 0, 0, 0.2),
                    (6.0, 0.0, 0, 3, 0.0),
                    (4.0, 0.0, 0, 0, 0.0),
                ]
            )
        ]
    )
    decisions = apply_policy(frame, np.array([0.9, 0.9, 0.6, 0.1]), settings)
    assert [decision.state for decision in decisions] == [
        "SENSOR_CHECK",
        "ESCALATE",
        "WATCH",
        "NORMAL",
    ]
    assert decisions[0].evidence == ["temperature_missing", "recent_missingness"]
    assert "temperature_outside_configured_profile" in decisions[1].evidence
