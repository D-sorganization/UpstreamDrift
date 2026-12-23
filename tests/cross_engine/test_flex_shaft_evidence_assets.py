"""R11 (#12691) evidence gate: the chain-shaft receipt covers every chain engine.

The parity tests in ``test_flex_shaft_parity.py`` run only where an engine is
installed.  This gate is engine-free: it reads the committed receipt and fails
closed when an engine in ``CHAIN_ENGINES`` has no impact-window deflection
entry, when an entry differs from the MuJoCo chain by more than the tolerance,
or when the overlay figure is missing.

The native-still tests read the committed stills manifest the same way: no
engine is needed to check the image hashes and the recorded rollout numbers,
and a missing manifest, engine or image fails.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching.club_shaft_chain import (
    CHAIN_ENGINES,
    verify_chain_receipt,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/development/full_body_models/evidence/flex_shaft/r11"
RECEIPT = EVIDENCE / "r11_chain_receipt.json"
FIGURE = EVIDENCE / "r11_chain_deflection_impact_window.png"
CHAPTER = ROOT / "manuals/upstreamdrift/chapters/67-flexible-golf-shaft.qmd"
#: Evidence-gate bound (not a parity tolerance) on the Clubhead deflection
#: difference to the MuJoCo chain from the window start to contact, metres.
#: Recorded differences are at most 1.3e-10 m against deflections of 0.1 m or
#: more; the replay parity tolerances stay in ``test_flex_shaft_parity.py``.
DEFLECTION_ATOL_M = 1e-8
#: The same bundle must have been replayed by every engine.
REFERENCE_ENGINE = "mujoco"


@pytest.fixture(scope="module")
def receipt() -> dict:
    return json.loads(RECEIPT.read_text(encoding="utf-8"))


def test_receipt_has_an_impact_window_entry_for_every_chain_engine(
    receipt: dict,
) -> None:
    recorded = set(receipt["impact_window"]["engines"])
    assert recorded == set(CHAIN_ENGINES), (
        f"missing {sorted(set(CHAIN_ENGINES) - recorded)}, "
        f"unexpected {sorted(recorded - set(CHAIN_ENGINES))}"
    )


def test_each_engine_matches_the_mujoco_deflection(receipt: dict) -> None:
    # Recomputed verdict (DbC + relative bound); recorded values alone are
    # not trusted (#12691 forged-record gate, test_flex_shaft_receipt_verifier).
    assert verify_chain_receipt(receipt)["pass"] is True
    engines = receipt["impact_window"]["engines"]
    assert engines[REFERENCE_ENGINE]["max_deflection_difference_vs_mujoco_m"] == 0.0
    for name, entry in engines.items():
        assert entry["max_deflection_difference_vs_mujoco_m"] <= DEFLECTION_ATOL_M, name


def test_receipt_does_not_claim_a_supported_engine_is_refused(receipt: dict) -> None:
    refusal = receipt["refusal"].lower()
    for name in CHAIN_ENGINES:
        assert name not in refusal, (
            f"{name} supports the chain but the receipt says refused"
        )
    assert "simscape" in refusal


def test_overlay_figure_is_committed() -> None:
    assert FIGURE.is_file() and FIGURE.stat().st_size > 10_000


#: Engines the previous run (#12951) replayed before Drake and Pinocchio joined.
PREVIOUS_RUN_ENGINES = {"mujoco", "opensim", "myosuite"}


def test_previous_run_keeps_its_engine_block(receipt: dict) -> None:
    engines = receipt["previous_run"]["impact_window"]["engines"]
    assert set(engines) == PREVIOUS_RUN_ENGINES
    assert engines[REFERENCE_ENGINE]["max_deflection_difference_vs_mujoco_m"] == 0.0
    for name, entry in engines.items():
        assert entry["max_deflection_difference_vs_mujoco_m"] <= DEFLECTION_ATOL_M, name


def _latex_sci(value: float) -> str:
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa} \\times 10^{{{int(exponent)}}}"


def test_manual_chapter_quotes_the_current_receipt(receipt: dict) -> None:
    text = CHAPTER.read_text(encoding="utf-8")
    for name, entry in receipt["impact_window"]["engines"].items():
        difference = entry["max_deflection_difference_vs_mujoco_m"]
        if difference:
            assert _latex_sci(difference) in text, name
    previous = receipt["previous_run"]["impact_window"]["engines"]["opensim"]
    stale = _latex_sci(previous["max_deflection_difference_vs_mujoco_m"])
    assert f"to ${stale}$ m" not in text


# --- criterion 5: native impact-window stills --------------------------------------

STILLS = EVIDENCE / "native_stills"
MANIFEST = STILLS / "native_stills_manifest.json"
#: Python distribution whose version identifies each engine.
ENGINE_DISTRIBUTION = {
    "mujoco": "mujoco",
    "drake": "drake",
    "pinocchio": "pin",
    "opensim": "opensim",
    "myosuite": "myosuite",
}
#: The bend must be large enough to see: far above a pixel at this framing.
MIN_VISIBLE_DEFLECTION_M = 0.05
MAX_STILL_BYTES = 150_000


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, EVIDENCE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def manifest() -> dict[str, Any]:
    assert MANIFEST.is_file(), f"no native stills manifest at {MANIFEST}"
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_every_chain_engine_has_native_stills_of_one_bundle(
    manifest: dict[str, Any],
) -> None:
    assert manifest["issue"] == 12691
    assert set(manifest["engines"]) == set(CHAIN_ENGINES)
    assert len(manifest["bundle"]["sha256"]) == 64
    for name, entry in manifest["engines"].items():
        assert entry["bundle_sha256"] == manifest["bundle"]["sha256"], name
        assert entry["libraries"][ENGINE_DISTRIBUTION[name]], name
        assert entry["viewer"] and entry["environment"], name


def test_samples_lie_in_the_impact_window_and_reach_impact(
    manifest: dict[str, Any],
) -> None:
    bundle, samples = manifest["bundle"], manifest["samples"]
    times = [
        s["index"] * bundle["dt_s"] - bundle["impact_split_time_s"] for s in samples
    ]
    assert len(times) >= 3 and times == sorted(times)
    assert times[0] >= -0.08 and abs(times[-1]) <= bundle["dt_s"]
    np.testing.assert_allclose(
        [s["time_from_impact_s"] for s in samples], times, rtol=0, atol=1e-12
    )
    for name, entry in manifest["engines"].items():
        assert [s["index"] for s in entry["stills"]] == [s["index"] for s in samples], (
            name
        )


def test_stills_match_their_hashes_and_are_all_different(
    manifest: dict[str, Any],
) -> None:
    listed: dict[str, str] = {}
    for entry in manifest["engines"].values():
        for still in entry["stills"]:
            data = (STILLS / still["file"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == still["sha256"], still["file"]
            assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) <= MAX_STILL_BYTES
            assert list(struct.unpack(">2I", data[16:24])) == manifest["size_px"]
            listed[still["file"]] = still["sha256"]
    assert len(set(listed.values())) == len(manifest["samples"]) * len(CHAIN_ENGINES)
    assert set(listed) == {p.name for p in STILLS.glob("*.png")}


def test_each_engine_rollout_shows_the_mujoco_deflection(
    manifest: dict[str, Any],
) -> None:
    def deflections(name: str) -> np.ndarray:
        stills = manifest["engines"][name]["stills"]
        return np.array([s["deflection_m"] for s in stills], dtype=float)

    reference = deflections(REFERENCE_ENGINE)
    assert np.linalg.norm(reference, axis=1).min() > MIN_VISIBLE_DEFLECTION_M
    for name in CHAIN_ENGINES:
        difference = np.abs(deflections(name) - reference).max()
        assert difference <= DEFLECTION_ATOL_M, name


def test_recorded_deflections_follow_from_the_recorded_shaft_angles(
    manifest: dict[str, Any],
) -> None:
    """Forward kinematics of each engine's shaft angles gives its deflection."""
    pytest.importorskip("mujoco")
    from src.shared.python.motion_matching.club_models import DRIVER
    from src.shared.python.motion_matching.club_shaft_chain import (
        apply_shaft_chain,
        build_shaft_chain,
    )
    from src.shared.python.motion_matching.same_input import VectorPlant

    seed = EVIDENCE.parents[1] / "ground_support/anthro_driver_seeds"
    rigid = json.loads((seed / "full_body_spec_hipcal_scaled.json").read_bytes())
    spec = apply_shaft_chain(rigid, build_shaft_chain(DRIVER))
    plant = VectorPlant("mujoco", json.dumps(spec).encode())
    shaft = [
        plant.coordinate_order.index(n) for n in spec["club"]["shaft"]["coordinates"]
    ]
    placement = next(f["placement"] for f in spec["frames"] if f["name"] == "Clubhead")
    deflection_series = _script("chain_deflection").deflection_series
    for name, entry in manifest["engines"].items():
        q = np.zeros((len(entry["stills"]), plant.nv))
        q[:, shaft] = [s["shaft_q_rad"] for s in entry["stills"]]
        np.testing.assert_allclose(
            deflection_series(plant, q, shaft, placement),
            [s["deflection_m"] for s in entry["stills"]],
            rtol=0,
            atol=DEFLECTION_ATOL_M,
            err_msg=name,
        )


# --- the renderer's own checks -----------------------------------------------------


def _picture(column: int) -> np.ndarray:
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    image[:, column : column + 20] = 200
    return image


def test_capture_check_keeps_the_second_capture_of_every_sample() -> None:
    a, b = _picture(0), _picture(40)
    kept = _script("render_native_stills").verified_stills([b, a, a, b, b])
    np.testing.assert_array_equal(kept, [a, b])


@pytest.mark.parametrize(
    ("captures", "reason"),
    [
        ([0, None, None, 40, 40], "blank"),
        ([40, 40, 0, 0, 40], "changed between"),  # viewer one capture behind
        ([0, 0, 0, 0, 0], "same picture"),  # viewer never redrew
    ],
)
def test_capture_check_refuses_blank_late_and_stale_frames(
    captures: list[int | None], reason: str
) -> None:
    blank = np.full((60, 80, 3), 255, dtype=np.uint8)
    frames = [blank if c is None else _picture(c) for c in captures]
    with pytest.raises(RuntimeError, match=reason):
        _script("render_native_stills").verified_stills(frames)
