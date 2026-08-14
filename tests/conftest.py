from __future__ import annotations

from pathlib import Path

import pytest

from soguknobet.config import Settings, load_settings


@pytest.fixture(scope="session")
def settings() -> Settings:
    return load_settings(Path(__file__).parents[1] / "configs/default.yml")
