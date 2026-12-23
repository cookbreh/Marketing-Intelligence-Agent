"""The app must recover as soon as the API is ready."""

from __future__ import annotations

from src.app.api_cache import cache_answers


def test_failed_request_is_tried_again_and_answers_are_cached():
    calls = []

    @cache_answers(ttl=60, failed={"status": "offline"})
    def health(name: str) -> dict:
        calls.append(name)
        if len(calls) == 1:
            raise ConnectionError("the API is still starting")
        return {"status": "ok"}

    assert health("api") == {"status": "offline"}
    assert health("api") == {"status": "ok"}
    assert health("api") == {"status": "ok"}
    assert len(calls) == 2
