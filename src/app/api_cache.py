"""Cache answers from the API, but never a failed request."""

from __future__ import annotations

import functools
from typing import Any, Callable, Dict

import streamlit as st

Fetch = Callable[..., Dict[str, Any]]


def cache_answers(ttl: int, failed: Dict[str, Any]) -> Callable[[Fetch], Fetch]:
    """Like `st.cache_data`, but a function that raises returns `failed` and is asked again next time.

    With `st.cache_data` alone, an app opened before the API is ready would show "not reachable"
    until the cache expires, even after a reload.
    """

    def decorate(fetch: Fetch) -> Fetch:
        cached = st.cache_data(ttl=ttl)(fetch)  # Streamlit does not cache exceptions

        @functools.wraps(fetch)
        def call(*args: Any) -> Dict[str, Any]:
            try:
                return cached(*args)
            except Exception:
                return dict(failed)

        return call

    return decorate
