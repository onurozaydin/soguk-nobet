from __future__ import annotations

import numpy as np
import pandas as pd

from soguknobet.config import Settings

FEATURE_COLUMNS = [
    "temperature_c",
    "humidity_pct",
    "battery_pct",
    "door_open",
    "temp_delta",
    "temp_distance_target",
    "temp_roll_mean_5",
    "temp_roll_std_5",
    "temp_roll_mean_15",
    "temp_roll_std_15",
    "temp_slope_5",
    "humidity_delta",
    "door_open_count_10",
    "temp_missing_10",
    "flatline_length",
]


def _flatline_lengths(values: pd.Series[float], tolerance: float = 0.002) -> pd.Series[float]:
    output = np.zeros(len(values), dtype=float)
    run = 0
    previous = np.nan
    for idx, value in enumerate(values.to_numpy(dtype=float)):
        if np.isfinite(value) and np.isfinite(previous) and abs(value - previous) <= tolerance:
            run += 1
        else:
            run = 0
        output[idx] = run
        previous = value
    return pd.Series(output, index=values.index)


def build_features(frame: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    data = data.sort_values(["shipment_id", "timestamp"]).reset_index(drop=True)
    targets = {name: profile.target_c for name, profile in settings.profiles.items()}
    data["target_c"] = data["product_profile"].map(targets)
    grouped = data.groupby("shipment_id", sort=False, group_keys=False)
    data["temp_delta"] = grouped["temperature_c"].diff()
    data["humidity_delta"] = grouped["humidity_pct"].diff()
    data["temp_distance_target"] = (data["temperature_c"] - data["target_c"]).abs()

    for window in (5, 15):
        rolling = grouped["temperature_c"].rolling(window, min_periods=2)
        data[f"temp_roll_mean_{window}"] = rolling.mean().reset_index(level=0, drop=True)
        data[f"temp_roll_std_{window}"] = rolling.std().reset_index(level=0, drop=True)

    data["temp_slope_5"] = grouped["temperature_c"].diff(4) / 4.0
    data["door_open_count_10"] = (
        grouped["door_open"].rolling(10, min_periods=1).sum().reset_index(level=0, drop=True)
    )
    data["temp_missing_10"] = (
        data["temperature_c"]
        .isna()
        .groupby(data["shipment_id"])
        .rolling(10, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    data["flatline_length"] = grouped["temperature_c"].apply(_flatline_lengths)
    data["door_open"] = data["door_open"].astype(int)
    return data
