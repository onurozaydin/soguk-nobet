from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from soguknobet.api import app, get_service


class FakeService:
    def score(self, records: list[dict[str, object]]) -> dict[str, object]:
        return {"shipments_scored": 1, "records_received": len(records), "decisions": []}


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    app.dependency_overrides[get_service] = lambda: FakeService()
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_triage_rejects_short_history(client: TestClient) -> None:
    response = client.post("/v1/triage", json={"readings": []})
    assert response.status_code == 422


def test_triage_with_dependency_override(client: TestClient) -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    readings = [
        {
            "shipment_id": "TEST-1",
            "timestamp": (start + timedelta(minutes=i)).isoformat(),
            "product_profile": "chilled_food",
            "temperature_c": 4.0 + i * 0.1,
            "humidity_pct": 55.0,
            "door_open": False,
            "battery_pct": 95.0,
        }
        for i in range(3)
    ]
    response = client.post("/v1/triage", json={"readings": readings})
    assert response.status_code == 200
    assert response.json()["records_received"] == 3
