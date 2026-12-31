"""Synthetic parity across the actual tracer controls and API route."""

from dataclasses import replace

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("matplotlib")

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PyQt6.QtTest import QSignalSpy

from src.api.routes.shot_lab import router
from src.shared.python.physics.shot_lab import simulate
from src.shared.python.physics.shot_presets import preset
from src.shared.python.physics.shot_sampling import Spreads, sample

pytestmark = pytest.mark.unit


def test_desktop_controls_and_replay(tracer_widget) -> None:
    lab = tracer_widget.shot_lab
    assert "has no effect" in lab.hint.text()
    assert not lab.values["grip_gain"].isEnabled()
    lab.preset.setCurrentIndex(lab.preset.findData("fade"))
    assert lab.values["grip_gain"].value() == 0.5
    assert lab.values["grip_gain"].isEnabled()
    lab.left.setChecked(True)
    lab.values["aim_deg"].setValue(2)
    lab.spreads["ball_mm"].setValue(8)
    lab.count.setValue(6)
    lab.seed.setValue(71)
    request = lab.request()
    assert request.scenario() == replace(preset("fade", left=True), aim_deg=2)
    assert request.spreads == Spreads(ball_mm=8)
    lab.setup.setChecked(False)
    assert not lab.request().setup and lab.request().residual
    lab.setup.setChecked(True)
    spy = QSignalSpy(lab.finished)
    lab.run.click()
    assert not lab.run.isEnabled()
    assert spy.wait(30000), lab.status.text()
    assert lab.result is not None, lab.status.text()
    desktop = lab.result.model_dump(mode="json")
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    web = TestClient(app).post(
        "/api/v1/tools/shot-lab/preview", json=request.model_dump(mode="json")
    )
    assert web.status_code == 200
    assert desktop == web.json()
    expected = sample(request.scenario(), request.spreads, seed=71, count=6)
    assert lab.result.groups[-1].flights == list(map(simulate, expected))
    assert len(desktop["plots"]) == 4
    assert all(plot["png"].startswith("iVBOR") for plot in desktop["plots"])
    for label in (
        "Simulated",
        "Assumed variability",
        "Golfer does not adapt",
        "distance unvalidated (#15443)",
        "Seed 71",
        "6 attempts",
    ):
        assert label in lab.status.text()
    lab.residual.setChecked(False)
    assert lab.result is None
    assert not lab.request().residual
    lab.preset.setCurrentIndex(0)
    assert lab.values["grip_gain"].value() == 0
