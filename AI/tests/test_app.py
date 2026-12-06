"""Smoke-test every Streamlit page with Streamlit's own test runner (no browser needed)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGES = ["Overview", "1. Data workflow", "2. Occupancy detector", "3. No-show predictor",
         "4. Ghost booking audit", "5. Limitations & ethics"]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_without_error(page):
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception


def test_invalid_file_shows_friendly_error():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.sidebar.radio[0].set_value("1. Data workflow").run()
    at.selectbox[0].set_value("Invalid file (wrong columns)").run()
    assert not at.exception
    assert any("can't be used" in e.value for e in at.error)


def test_dirty_file_shows_warnings_and_cleans():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.sidebar.radio[0].set_value("1. Data workflow").run()
    at.selectbox[0].set_value("Dirty sample (injected errors, to see cleaning)").run()
    assert not at.exception
    assert len(at.warning) >= 3
