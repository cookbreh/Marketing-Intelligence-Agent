"""The Streamlit app is started as a script, so no other test imports it."""

from __future__ import annotations

import ast
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "src" / "app" / "streamlit_app.py"


def test_streamlit_app_parses_on_this_python_version():
    ast.parse(APP.read_text(encoding="utf-8"))
