from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Profile:
    name: str
    target_c: float
    min_c: float
    max_c: float


@dataclass(frozen=True)
class Settings:
    seed: int
    raw: dict[str, Any]

    @property
    def profiles(self) -> dict[str, Profile]:
        return {name: Profile(name=name, **values) for name, values in self.raw["profiles"].items()}


def load_settings(path: str | Path = "configs/default.yml") -> Settings:
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration not found: {config_path}")
    with config_path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict) or "seed" not in raw or "profiles" not in raw:
        raise ValueError("Configuration must contain seed and profiles")
    return Settings(seed=int(raw["seed"]), raw=raw)
