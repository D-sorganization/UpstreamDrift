"""#14727: a same-input reference discloses the clubface it actually carries.

The SHOW C3c-3b swing shipped with an unobserved club roll (about 54 deg about the
shaft, reading about -58 deg at impact) and nothing in production measured a
bundle's face. The owner interim (2026-11-05) keeps the observed checks and requires
the baseline face disclosed, so a reference that loses it fails a test, not a render.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_matching.same_input.reference import (
    face_baseline_disclosure,
    reference_face_degrees,
)

ROOT = Path(__file__).resolve().parents[4]
EVIDENCE = ROOT / "docs/development/full_body_models/evidence"
TRUNK = EVIDENCE / "trunk_visuals"
RUN_DIR = EVIDENCE / "ground_support/anthro_driver_drake"

#: A2 neutral address of this capture (guarded in #14721) with the #16307 tolerance.
ADDRESS_FACE_DEG = 5.5
ADDRESS_TOLERANCE_DEG = 2.0
#: The legacy baseline of #14727: about 54 deg of shaft roll put the face near
#: -58 deg, so inside this bound the reference still carries the observed one.
LEGACY_UNOBSERVED_FACE_DEG = 45.0


def _impact_time_s() -> float:
    receipt = json.loads((RUN_DIR / "receipt.json").read_text(encoding="utf-8"))
    return float(receipt["ik"]["impact_split"]["impact_time_s"])


@pytest.mark.unit
def test_the_address_and_impact_angles_are_measured_from_the_series() -> None:
    time_s = np.linspace(0.0, 1.65, 1651)
    face = np.linspace(5.5, -55.0, 1651)
    impact_s = 1.3252370390234545
    record = face_baseline_disclosure(face, time_s, impact_time_s=impact_s)
    assert record["address_deg"] == pytest.approx(5.5, abs=1e-12)
    assert record["impact_deg"] == pytest.approx(
        float(np.interp(impact_s, time_s, face)), abs=1e-9
    )
    assert record["face_observable"] is True
    assert record["observed_frames"] == record["frames"] == 1651
    assert (record["min_deg"], record["max_deg"]) == pytest.approx((-55.0, 5.5))


@pytest.mark.unit
def test_the_square_time_is_the_band_entry_nearest_the_impact() -> None:
    time_s = np.linspace(0.0, 2.0, 2001)
    # Enters the 1 deg band at 0.38 s (falling) and again at 1.58 s (rising).
    face = np.where(time_s < 1.0, 20.0 - 50.0 * time_s, -30.0 + 50.0 * (time_s - 1.0))
    record = face_baseline_disclosure(
        face, time_s, impact_time_s=1.325, square_band_deg=1.0
    )
    assert record["square_time_s"] == pytest.approx(1.58, abs=2e-3)
    never = face_baseline_disclosure(
        np.linspace(40.0, 60.0, 101), np.linspace(0.0, 1.0, 101)
    )
    assert never["square_time_s"] is None


@pytest.mark.unit
def test_an_angle_across_the_half_turn_stays_on_its_own_side() -> None:
    """Naive interpolation of +-180 deg would report a square face here."""
    record = face_baseline_disclosure(
        np.array([179.0, 179.9, -179.0]), np.array([0.0, 0.5, 1.0]), impact_time_s=0.75
    )
    assert abs(record["impact_deg"]) > 170.0
    assert record["square_time_s"] is None


@pytest.mark.unit
def test_unobserved_frames_are_counted_and_never_zero_filled() -> None:
    """No zero stands in for a face the triad never observed (#14756 P7)."""
    record = face_baseline_disclosure(
        np.r_[10.0, 8.0, np.nan, np.nan, np.nan, -8.0, -20.0],
        np.linspace(0.0, 1.0, 7),
        impact_time_s=0.5,
    )
    assert (record["observed_frames"], record["face_observable"]) == (4, False)
    assert (record["min_deg"], record["max_deg"]) == pytest.approx((-20.0, 10.0))
    empty = face_baseline_disclosure(np.full(4, np.nan), np.linspace(0.0, 1.0, 4))
    assert empty["observed_frames"] == 0 and empty["face_observable"] is False
    for key in ("address_deg", "impact_deg", "square_time_s", "min_deg", "max_deg"):
        assert empty[key] is None


@pytest.mark.unit
def test_the_disclosure_fails_closed_on_bad_input() -> None:
    """Every unusable input is rejected rather than measured as a number."""
    clock = np.array([0.0, 1.0, 2.0])
    bad_inputs = [
        (np.zeros(3), np.array([0.0, 0.0, 1.0]), {}),
        (np.zeros(3), np.array([0.0, 1.0, np.nan]), {}),
        (np.zeros(4), clock, {}),
        (np.array([0, 1, 2], dtype=bool), clock, {}),
        (np.zeros(3), clock, {"impact_time_s": 3.0}),
        (np.zeros(3), clock, {"impact_time_s": np.nan}),
        (np.zeros(3), clock, {"square_band_deg": 0.0}),
        (np.zeros(3), clock, {"square_band_deg": np.nan}),
    ]
    for face, times, kwargs in bad_inputs:
        with pytest.raises(ValueError):
            face_baseline_disclosure(face, times, **kwargs)


@pytest.mark.unit
def test_reference_face_degrees_rejects_input_it_cannot_measure() -> None:
    """The contract is checked before any engine is loaded."""
    spec = json.dumps({"coordinate_order": ["a", "b"]}).encode()
    times = np.array([0.0, 0.001])
    with pytest.raises(ValueError, match="float"):
        reference_face_degrees(spec, times, np.array([[False, True], [True, True]]))
    with pytest.raises(ValueError, match="coordinate order"):
        reference_face_degrees(spec, times, np.zeros((2, 3)))
    with pytest.raises(ValueError, match="increasing"):
        reference_face_degrees(spec, np.array([0.0, 0.0]), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="finite"):
        reference_face_degrees(spec, np.array([0.0, np.inf]), np.zeros((2, 2)))


@pytest.mark.unit
@pytest.mark.requires_mujoco
@pytest.mark.timeout(300)
def test_the_committed_show_bundle_discloses_its_measured_face() -> None:
    """The shipped demo swing carries the observed face, and says so."""
    pytest.importorskip("mujoco")
    with np.load(TRUNK / "driver_v2_bundle.npz") as data:
        manifest = json.loads(str(data["manifest"]))
        q = np.asarray(data["reference_q"], dtype=np.float64)
    time_s = np.arange(q.shape[0], dtype=np.float64) * float(manifest["dt_s"])
    spec_bytes = (TRUNK / "full_body_v2_anthro_driver.json").read_bytes()
    record = face_baseline_disclosure(
        reference_face_degrees(spec_bytes, time_s, q),
        time_s,
        impact_time_s=_impact_time_s(),
    )
    assert record["face_observable"] is True
    assert record["address_deg"] == pytest.approx(
        ADDRESS_FACE_DEG, abs=ADDRESS_TOLERANCE_DEG
    )
    # Measured 21.95 deg at the 1.3230 s impact sample; the legacy unobserved
    # roll read -58 deg, so this fails if a regeneration loses the face.
    assert abs(record["impact_deg"]) < LEGACY_UNOBSERVED_FACE_DEG
    # Measured 1.3427 s, 19.7 ms after the impact sample, inside the 5 deg band.
    assert record["square_time_s"] == pytest.approx(_impact_time_s(), abs=0.06)
    assert record["min_deg"] < 0.0 < record["max_deg"]


@pytest.mark.integration
@pytest.mark.requires_mujoco
@pytest.mark.timeout(900)
def test_export_records_the_face_baseline_of_the_bundle_it_writes(
    tmp_path: Path,
) -> None:
    """A generated bundle states its face observability and measured face."""
    pytest.importorskip("mujoco")
    from scripts.same_input_bundle import export

    prov = export(RUN_DIR, tmp_path / "face.npz", 0.03)["provenance"]
    assert prov["face_observability"]["observed_frames"] == 618
    baseline = prov["face_baseline"]
    assert baseline["observed_frames"] == baseline["frames"]
    assert baseline["address_deg"] == pytest.approx(
        ADDRESS_FACE_DEG, abs=ADDRESS_TOLERANCE_DEG
    )
    # The 30 ms horizon ends long before the impact sample, reported as absent
    # rather than filled with an address reading.
    assert baseline["impact_deg"] is None
