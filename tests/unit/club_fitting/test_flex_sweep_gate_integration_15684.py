"""The F5 disclosure gate runs on the sweep the CLI publishes (#15684, UD-L-19).

The gate existed with no production caller, and its flag names matched nothing
the sweep emits. These tests pass a real sweep through it and check that the CLI
publishes no result when the gate refuses one.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from src.shared.python.club_fitting import __main__ as cli  # noqa: E402
from src.shared.python.club_fitting import bundle_input  # noqa: E402
from src.shared.python.club_fitting import shaft_flex_comparison_gate as gate  # noqa: E402
from src.shared.python.club_fitting.flex_sweep import (  # noqa: E402
    FlexRow,
    run_flex_sweep,
)
from src.shared.python.motion_matching import club_models as cm  # noqa: E402
from tests.unit.club_fitting.test_flex_sweep import FAST, HEAD, track  # noqa: E402

pytestmark = pytest.mark.unit

SHORT = dataclasses.replace(FAST, lead_in_s=0.01, post_impact_s=0.002)


@pytest.fixture(scope="module")
def rows() -> list[FlexRow]:
    return run_flex_sweep(track(), cm.DRIVER, HEAD, 0.0, ["Regular", "Stiff"], SHORT)


def _run_cli(monkeypatch, out: Path, rows: list[FlexRow]) -> int:
    shot = bundle_input.BundleShot(track(), HEAD, cm.DRIVER, 0.0, lambda run: {})
    monkeypatch.setattr(bundle_input, "load_bundle_shot", lambda *a: shot)
    monkeypatch.setattr(cli, "run_flex_sweep", lambda *a, **k: rows)
    return cli.main(["--bundle", "b.npz", "--out", str(out)])


def test_a_real_sweep_passes_the_gate_with_a_measured_grip_deviation(rows) -> None:
    assert [r.max_grip_deviation_m for r in rows] == [0.0, 0.0]
    verdict = gate.verify_flex_sweep(rows, "driver")
    assert verdict.passed and verdict.point_count == 2
    assert verdict.verified_flags == gate.REQUIRED_DISCLOSURE_FLAGS


@pytest.mark.parametrize("key", sorted(cli.DISCLOSURES))
def test_a_sweep_missing_one_disclosure_is_refused(rows, key: str) -> None:
    texts = {k: v for k, v in cli.DISCLOSURES.items() if k != key}
    with pytest.raises(ValueError, match="disclosure"):
        gate.verify_flex_sweep(rows, "driver", texts)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"max_grip_deviation_m": None}, "max_grip_deviation_m"),
        ({"max_grip_deviation_m": 1e-6}, "max_grip_deviation_m"),
        ({"max_grip_deviation_m": np.nan}, "max_grip_deviation_m"),
        ({"ei_profile_provenance": "measured_bench_ei_v1"}, "ei_profile_provenance"),
    ],
)
def test_one_bad_row_refuses_the_whole_sweep(rows, change, match) -> None:
    bad = [rows[0], dataclasses.replace(rows[1], **change)]
    with pytest.raises(ValueError, match=match):
        gate.verify_flex_sweep(bad, "driver")


def test_an_empty_sweep_is_refused() -> None:
    with pytest.raises(ValueError, match="point_count"):
        gate.verify_flex_sweep([], "driver")


def test_the_cli_publishes_a_sweep_that_passes(monkeypatch, tmp_path, rows) -> None:
    assert _run_cli(monkeypatch, tmp_path, rows) == 0
    payload = json.loads((tmp_path / "flex_sweep.json").read_text(encoding="utf-8"))
    assert [r["max_grip_deviation_m"] for r in payload["rows"]] == [0.0, 0.0]
    assert "default_not_measured" in payload["ei_profile_disclosure"]


def test_the_cli_writes_nothing_when_the_gate_refuses(
    monkeypatch, tmp_path, rows
) -> None:
    bad = [dataclasses.replace(rows[0], max_grip_deviation_m=0.01)]
    assert _run_cli(monkeypatch, tmp_path, bad) != 0
    assert list(tmp_path.iterdir()) == []
