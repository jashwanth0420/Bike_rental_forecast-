"""Headless Streamlit UI smoke and state-transition tests."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_boots_and_switches_date_and_model():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception

    # Switch to Baseline model
    at.radio[0].set_value("Baseline (Same-Hour Last Week)").run()
    assert not at.exception

    # Switch back to LightGBM and select Christmas Day (holiday in test period)
    at.radio[0].set_value("LightGBM (Selected Best Model)").run()
    at.selectbox[0].set_value("2012-12-25").run()
    assert not at.exception
