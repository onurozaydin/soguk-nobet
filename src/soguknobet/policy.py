from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from soguknobet.config import Settings


@dataclass(frozen=True)
class TriageDecision:
    timestamp: str
    shipment_id: str
    state: str
    risk_score: float
    confidence: float
    evidence: list[str]
    action: str


def _evidence(row: pd.Series[Any], profile_min: float, profile_max: float) -> list[str]:
    items: list[str] = []
    temperature = row.get("temperature_c")
    if pd.isna(temperature):
        items.append("temperature_missing")
    elif float(temperature) < profile_min or float(temperature) > profile_max:
        items.append("temperature_outside_configured_profile")
    if float(row.get("flatline_length", 0)) >= 5:
        items.append("sensor_flatline")
    if float(row.get("temp_missing_10", 0)) >= 0.3:
        items.append("recent_missingness")
    if float(row.get("door_open_count_10", 0)) >= 3:
        items.append("repeated_door_open")
    if abs(float(row.get("temp_slope_5", 0) or 0)) >= 0.15:
        items.append("rapid_temperature_change")
    return items[:4] or ["model_pattern_deviation"]


def apply_policy(
    features: pd.DataFrame, probabilities: np.ndarray, settings: Settings
) -> list[TriageDecision]:
    policy = settings.raw["policy"]
    decisions: list[TriageDecision] = []
    for (_, row), probability in zip(features.iterrows(), probabilities, strict=True):
        profile = settings.profiles[str(row["product_profile"])]
        missing_fraction = float(row.get("temp_missing_10", 0))
        flatline = float(row.get("flatline_length", 0)) >= 5
        evidence = _evidence(row, profile.min_c, profile.max_c)
        if missing_fraction > float(policy["max_missing_fraction"]) or flatline:
            state = "SENSOR_CHECK"
            action = "Verify probe placement, connectivity, and calibration before disposition."
            confidence = max(0.0, 1.0 - missing_fraction)
        elif probability >= float(policy["high_risk_threshold"]):
            state = "ESCALATE"
            action = "Open an incident and request a qualified cold-chain review."
            confidence = float(probability)
        elif probability >= float(policy["watch_threshold"]):
            state = "WATCH"
            action = "Increase monitoring frequency and inspect recent operating context."
            confidence = float(max(probability, 1 - probability))
        else:
            state = "NORMAL"
            action = "Continue monitoring."
            confidence = float(1 - probability)
        decisions.append(
            TriageDecision(
                timestamp=pd.Timestamp(row["timestamp"]).isoformat(),
                shipment_id=str(row["shipment_id"]),
                state=state,
                risk_score=round(float(probability), 6),
                confidence=round(confidence, 6),
                evidence=evidence,
                action=action,
            )
        )
    return decisions


def population_stability_index(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if len(reference) < bins or len(current) < bins:
        return 0.0
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), 1e-6, None)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
