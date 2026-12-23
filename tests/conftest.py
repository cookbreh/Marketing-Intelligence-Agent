"""Shared fixtures. The tests use the dataset in data/processed and never call a paid API."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api import main


@pytest.fixture
def client(monkeypatch):
    """API client with an empty rate limiter and no answer cache."""
    monkeypatch.setattr(main, "query_cache", None)
    main.rate_limiter._requests.clear()
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


@pytest.fixture
def use_orchestrator():
    """Make the API use the given object instead of the real orchestrator."""

    def _use(orchestrator) -> None:
        main.app.dependency_overrides[main.get_orchestrator] = lambda: orchestrator

    return _use
