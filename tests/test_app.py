"""Smoke test of the Streamlit dashboard (skipped if streamlit is not installed)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def _run(**sliders):
    at = AppTest.from_file(APP, default_timeout=60).run()
    for s in at.slider:
        if s.label in sliders:
            s.set_value(sliders[s.label])
    return at.run()


def test_app_runs_without_error():
    at = _run()
    assert not at.exception
    assert not at.error


def test_pressure_only_mimics_leak_but_mass_does_not():
    at = _run()
    mass = float(at.metric[1].value.split("±")[0])
    naive = float(at.metric[2].value.split("±")[0])
    assert abs(mass) < 0.1
    assert naive > 5.0


def test_known_leak_is_recovered():
    at = _run(**{"True leak (sccm)": 1.0})
    mass = float(at.metric[1].value.split("±")[0])
    assert abs(mass - 1.0) < 0.1
