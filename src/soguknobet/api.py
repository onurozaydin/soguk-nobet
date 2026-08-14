from __future__ import annotations

import os
from datetime import datetime
from functools import lru_cache
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from soguknobet import __version__
from soguknobet.service import TriageService

ProfileName = Literal["chilled_food", "frozen_food", "medicine_demo"]


class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shipment_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    timestamp: datetime
    product_profile: ProfileName
    temperature_c: float | None = Field(default=None, ge=-100, le=100)
    humidity_pct: float | None = Field(default=None, ge=0, le=100)
    door_open: bool
    battery_pct: float | None = Field(default=None, ge=0, le=100)


class TriageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    readings: list[Reading] = Field(min_length=3, max_length=1000)

    @field_validator("readings")
    @classmethod
    def chronological_per_shipment(cls, values: list[Reading]) -> list[Reading]:
        seen: set[tuple[str, datetime]] = set()
        for value in values:
            key = (value.shipment_id, value.timestamp)
            if key in seen:
                raise ValueError("duplicate shipment_id and timestamp")
            seen.add(key)
        return values


@lru_cache(maxsize=1)
def get_service() -> TriageService:
    return TriageService(
        model_dir=os.getenv("SOGUKNOBET_MODEL_DIR", "models"),
        config_path=os.getenv("SOGUKNOBET_CONFIG", "configs/default.yml"),
    )


app = FastAPI(
    title="SoğukNöbet API",
    version=__version__,
    description="Explainable cold-chain incident triage. Decision support only.",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/v1/triage")
def triage(
    request: TriageRequest,
    service: Annotated[TriageService, Depends(get_service)],
) -> dict[str, object]:
    try:
        records = [item.model_dump() for item in request.readings]
        return service.score(records)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
