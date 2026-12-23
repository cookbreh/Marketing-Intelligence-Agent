"""Integration tests for the FastAPI endpoints."""

from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.api.main import estimate_cost


@pytest.fixture
def orchestrator(use_orchestrator):
    mock = MagicMock()
    mock.invoke.return_value = {
        "intent": "sales",
        "final_answer": "Revenue increased by 15% last quarter.",
        "sources": [{"id": "1", "text": "Sample source", "score": 0.95}],
        "sales_result": {"total_revenue": 150000},
        "agents_used": ["sales"],
        "input_tokens": 500,
        "output_tokens": 200,
    }
    use_orchestrator(mock)
    return mock


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_query_returns_the_answer_with_sources(client, orchestrator):
    response = client.post("/query", json={"query": "What is our revenue?"})

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Revenue increased by 15% last quarter."
    assert data["agents_used"] == ["sales"]
    assert data["sources"][0]["text"] == "Sample source"
    orchestrator.invoke.assert_called_once_with("What is our revenue?")


def test_query_can_leave_out_the_sources(client, orchestrator):
    response = client.post(
        "/query", json={"query": "What is our revenue?", "include_sources": False}
    )

    assert response.status_code == 200
    assert response.json()["sources"] is None


@pytest.mark.parametrize(
    "payload",
    [{}, {"query": "Hi"}, {"query": "<script>alert(1)</script>"}, {"query": "x" * 1001}],
    ids=["missing", "too short", "script", "too long"],
)
def test_query_rejects_invalid_input(client, orchestrator, payload):
    assert client.post("/query", json=payload).status_code == 422
    orchestrator.invoke.assert_not_called()


def test_query_does_not_accept_get(client):
    assert client.get("/query").status_code == 405


def test_query_limits_bursts(client, orchestrator):
    codes = [
        client.post("/query", json={"query": "What is our revenue?"}).status_code for _ in range(6)
    ]

    assert codes == [200] * 5 + [429]


def test_dataset_stats(client):
    stats = client.get("/stats").json()

    assert stats["total_orders"] == 98_666
    assert stats["total_reviews"] == 40_977


def test_weekly_forecast_uses_prophet(client):
    points = client.get("/stats/forecast-demo").json()
    weeks = pd.to_datetime([point["period"] for point in points])
    forecast = [point for point in points if point["type"] == "forecast"]

    assert len(forecast) == 8
    assert all(point["value"] > 0 for point in forecast)
    assert set(weeks.day_name()) == {"Monday"}
    # Only Prophet gives a range. The simpler fallback does not.
    assert all(p["value_lower"] < p["value"] < p["value_upper"] for p in forecast)


def test_cost_estimate():
    # $0.20 per million input tokens and $0.50 per million output tokens
    assert estimate_cost({"input_tokens": 1_000_000, "output_tokens": 1_000_000}) == 0.70
    assert estimate_cost({}) == 0.0
