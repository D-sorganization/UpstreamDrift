"""Check the actual rendered labels, paired distribution and H.264 response."""

from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import ImageDraw

from src.api.routes.shot_lab import router
from src.shared.python.physics.shot_sampling import Spreads
from src.tools.shot_pattern_analysis import shot_lab_video as video
from src.tools.shot_pattern_analysis.shot_lab_preview import LabRequest, preview

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["fade", "draw", "low", "high"])
def test_every_shape_burns_actual_assumptions(name, monkeypatch) -> None:
    result = preview(
        LabRequest(
            preset=name,
            left=True,
            seed=731,
            count=8,
            spreads=Spreads(aim_deg=1.25, strike_high_mm=5),
            residual=False,
        )
    )
    calls = []
    draw_text = ImageDraw.ImageDraw.text

    def record(self, xy, text, *args, **kwargs):
        calls.append(text)
        return draw_text(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    first = next(video.frames(result))
    assert first.shape == (1080, 1920, 3)
    assert first.dtype == np.uint8
    words = " ".join(calls)
    for text in (
        name.title(),
        "Neutral",
        "Simulated",
        "Golfer does not adapt",
        "distance unvalidated (#15443)",
        "Assumed variability",
        "Seed 731",
        "8 attempts",
        "Aim 1.25°",
        "Height 5 mm",
        "Residual SD (off)",
        "Left-handed",
        "Small Sample",
        "Retention",
    ):
        assert text in words
    for label, value in (
        ("Alignment", result.request.scenario().alignment_gain),
        ("Grip", result.request.scenario().grip_gain),
    ):
        assert f"{label} {value:g}" in words


def test_no_selected_distribution_refuses_export() -> None:
    request = LabRequest()
    result = preview(
        LabRequest(
            values=request.values | {"strike_toe_mm": 80},
            count=3,
            setup=False,
            residual=False,
        )
    )
    assert result.plots  # the neutral baseline alone is insufficient
    with pytest.raises(ValueError, match="valid flight"):
        next(video.frames(result))


def test_web_download_decodes_and_holds_labels(tmp_path: Path) -> None:
    import imageio_ffmpeg

    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    request = LabRequest(preset="fade", seed=71, count=32)
    response = TestClient(app).post(
        "/api/v1/tools/shot-lab/video", json=request.model_dump(mode="json")
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "video/mp4"
    assert 'filename="shot-lab-fade.mp4"' in response.headers["content-disposition"]
    path = tmp_path / "fade.mp4"
    path.write_bytes(response.content)
    decoded = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    metadata = next(decoded)
    assert metadata["codec"] == "h264"
    assert metadata["size"] == (1920, 1080)
    assert metadata["fps"] == video.FPS
    first = np.frombuffer(next(decoded), dtype=np.uint8).reshape(1080, 1920, 3)
    last = first
    count = 1
    for raw in decoded:
        count += 1
        last = np.frombuffer(raw, dtype=np.uint8).reshape(first.shape)
    assert count == video.FRAME_COUNT
    expected = next(video.frames(preview(request)))
    # Compare both decoded frames to the original raster, allowing H.264 color loss.
    for strip in (slice(0, 150), slice(850, 1080)):
        for frame in (first, last):
            assert np.std(frame[strip]) > 20
            assert np.abs(frame[strip].astype(float) - expected[strip]).mean() < 5
    assert (
        np.count_nonzero(np.abs(first[250:740].astype(int) - last[250:740]) > 60) > 2000
    )


def test_encoder_failure_returns_no_movie(monkeypatch) -> None:
    def unavailable(result):
        raise OSError("unavailable")

    monkeypatch.setattr(video, "encode", unavailable)
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    client = TestClient(app)
    response = client.post("/api/v1/tools/shot-lab/video", json={"count": 1})
    assert response.status_code == 503
    assert "H.264" in response.json()["detail"]
    assert "content-disposition" not in response.headers
    assert (
        client.post("/api/v1/tools/shot-lab/video", json={"count": 1001}).status_code
        == 422
    )
