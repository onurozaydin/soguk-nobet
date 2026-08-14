from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from soguknobet.config import Settings

INCIDENTS = ("none", "cooling_failure", "door_left_open", "sensor_drift", "sensor_stuck", "dropout")


@dataclass(frozen=True)
class SyntheticDataSummary:
    rows: int
    shipments: int
    incident_shipments: int
    incident_counts: dict[str, int]


def _incident_schedule(
    rng: np.random.Generator, length: int, incident_rate: float
) -> tuple[str, int, int]:
    if rng.random() >= incident_rate:
        return "none", length + 1, length + 1
    incident = str(rng.choice(INCIDENTS[1:]))
    start = int(rng.integers(length // 3, length * 2 // 3))
    duration = int(rng.integers(25, 70))
    return incident, start, min(length, start + duration)


def generate_synthetic_shipments(settings: Settings) -> tuple[pd.DataFrame, SyntheticDataSummary]:
    """Generate reproducible labelled telemetry; it is not observed operational data."""
    cfg = settings.raw["data"]
    rng = np.random.default_rng(settings.seed)
    profile_names = sorted(settings.profiles)
    rows: list[dict[str, object]] = []
    incident_counts = {name: 0 for name in INCIDENTS}
    base_time = datetime(2026, 1, 5, 8, 0, tzinfo=UTC)

    for shipment_idx in range(int(cfg["shipments"])):
        shipment_id = f"SYN-{shipment_idx:04d}"
        profile_name = profile_names[shipment_idx % len(profile_names)]
        profile = settings.profiles[profile_name]
        length = int(cfg["readings_per_shipment"])
        incident, start, end = _incident_schedule(rng, length, float(cfg["incident_rate"]))
        incident_counts[incident] += 1
        temp = profile.target_c + rng.normal(0, 0.22)
        humidity = 55.0 + rng.normal(0, 2.0)
        battery = 96.0 - rng.random() * 5.0
        stuck_value = temp

        for minute in range(length):
            active = start <= minute < end
            door_open = bool(rng.random() < 0.015)
            temp += 0.10 * (profile.target_c - temp) + rng.normal(0, 0.10)
            humidity += 0.06 * (55.0 - humidity) + rng.normal(0, 0.45)
            battery -= float(rng.uniform(0.002, 0.012))

            if active and incident == "cooling_failure":
                temp += 0.18 + rng.normal(0, 0.04)
            elif active and incident == "door_left_open":
                door_open = True
                temp += 0.13 + rng.normal(0, 0.05)
                humidity += 0.45
            elif active and incident == "sensor_drift":
                temp += 0.07
            elif active and incident == "sensor_stuck":
                temp = stuck_value

            temperature: float | None = round(float(temp), 3)
            humidity_value: float | None = round(float(np.clip(humidity, 0, 100)), 3)
            if active and incident == "dropout" and rng.random() < 0.82:
                temperature = None
                humidity_value = None

            rows.append(
                {
                    "shipment_id": shipment_id,
                    "timestamp": base_time + timedelta(days=shipment_idx, minutes=minute),
                    "product_profile": profile_name,
                    "temperature_c": temperature,
                    "humidity_pct": humidity_value,
                    "door_open": door_open,
                    "battery_pct": round(float(max(battery, 0)), 3),
                    "incident_type": incident if active else "none",
                    "is_incident": int(active),
                }
            )

    frame = pd.DataFrame(rows).sort_values(["shipment_id", "timestamp"]).reset_index(drop=True)
    summary = SyntheticDataSummary(
        rows=len(frame),
        shipments=int(frame["shipment_id"].nunique()),
        incident_shipments=int(sum(v for k, v in incident_counts.items() if k != "none")),
        incident_counts=incident_counts,
    )
    return frame, summary


def validate_telemetry(frame: pd.DataFrame) -> list[str]:
    required = {
        "shipment_id",
        "timestamp",
        "product_profile",
        "temperature_c",
        "humidity_pct",
        "door_open",
        "battery_pct",
    }
    errors: list[str] = []
    missing = required.difference(frame.columns)
    if missing:
        errors.append(f"missing_columns={sorted(missing)}")
        return errors
    if frame.empty:
        errors.append("empty_dataset")
    if frame.duplicated(["shipment_id", "timestamp"]).any():
        errors.append("duplicate_shipment_timestamp")
    if frame["shipment_id"].isna().any():
        errors.append("null_shipment_id")
    if not frame["humidity_pct"].dropna().between(0, 100).all():
        errors.append("humidity_out_of_range")
    if not frame["battery_pct"].dropna().between(0, 100).all():
        errors.append("battery_out_of_range")
    parsed = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    if parsed.isna().any():
        errors.append("invalid_timestamp")
    return errors
