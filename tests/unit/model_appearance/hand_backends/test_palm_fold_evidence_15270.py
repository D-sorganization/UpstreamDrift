"""The fold comparison must run from this checkout and score the rendered pairs."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.model_appearance.hand_backends.qa import load_hand_visual_quality
from src.shared.python.model_appearance.hand_backends.skinned_settings import (
    default_settings,
)


@pytest.mark.slow
@pytest.mark.timeout(480)
def test_palm_report_renders_and_scores_each_pose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("matplotlib")
    image = pytest.importorskip("PIL.Image")
    from docs.development.full_body_models.evidence.palm_on_thumb import (
        render_palm_on_thumb as render,
    )

    monkeypatch.setattr(sys, "argv", ["render_palm_on_thumb.py"])
    monkeypatch.delenv("HAND_RENDERER_ROOT", raising=False)
    monkeypatch.setattr(render, "OUT", tmp_path)
    assert render.main() == 0
    records = json.loads(capsys.readouterr().out)
    assert list(records) == ["owner_unfolded", "owner_palm_fold", "owner_trial_pads"]
    quality: Mapping[str, Any] = load_hand_visual_quality()
    for name, record in records.items():
        receipt = record["receipt"]
        fold = default_settings().pair_palm_fold.max_deg
        assert receipt["fold_max_deg"] == (fold if name == "owner_palm_fold" else 0)
        assert receipt["qualified"] is False
        shares = receipt["wrap_shares"]
        assert receipt["median_wrap_share"] == pytest.approx(np.median(shares))
        assert receipt["min_thumb_wrap_share"] == quality["min_thumb_wrap_share"]
        assert record["thumb_wrap_share"] == [round(v, 2) for v in shares]
    assert max(records["owner_palm_fold"]["thumb_gaps_mm"]) <= (
        1e3 * float(quality["max_thumb_channel_gap_m"])
    )
    assert any("skin" in f for f in records["owner_trial_pads"]["receipt"]["failures"])
    for kind in ("stills", "sections"):
        with image.open(tmp_path / f"palm_on_thumb_{kind}.png") as sheet:
            rows = np.array_split(np.asarray(sheet), len(records))
            assert all(np.ptp(row) > 0 for row in rows)
            assert not np.array_equal(rows[0], rows[1])
