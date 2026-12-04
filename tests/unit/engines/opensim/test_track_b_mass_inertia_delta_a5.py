"""TDD tests for the Track B vs. canonical-v2 mass/inertia delta report (#15793 A5)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.engines.physics_engines.opensim.python.motion_matching import (
    track_b_mass_inertia_delta as rtb,
)
from src.engines.physics_engines.opensim.python.motion_matching.exact_mass_id_parity import (  # noqa: E501
    BodyInertialSpec,
)

pytestmark = [pytest.mark.unit]


def _osim(
    tmp_path: Path,
    bodies: tuple[tuple[str, float, str, str], ...],
) -> Path:
    """Write a minimal OpenSim 4 document with the given bodies."""
    body_xml = "".join(
        f'<Body name="{n}"><mass>{m!r}</mass><mass_center>{c}</mass_center>'
        f"<inertia>{i}</inertia></Body>"
        for n, m, c, i in bodies
    )
    xml = (
        '<?xml version="1.0" encoding="UTF-8" ?>'
        '<OpenSimDocument Version="40000"><Model name="raj">'
        f"<BodySet><objects>{body_xml}</objects></BodySet>"
        "</Model></OpenSimDocument>"
    )
    path = tmp_path / "raj.osim"
    path.write_text(xml, encoding="utf-8")
    return path


_TB = (
    ("pelvis", 11.777, "-0.0707 0 0", "0.1028 0.0871 0.0579 0 0 0"),
    ("torso", 26.8266, "-0.03 0.32 0", "1.4745 0.7555 1.4314 0 0 0"),
    ("patella_r", 0.0862, "0.0018 0.0264 0", "2.87e-06 1.311e-05 1.311e-05 0 0 0"),
)


def _canonical() -> tuple[rtb.SegmentInertials, ...]:
    return rtb.segment_inertials_from_specs(
        (
            BodyInertialSpec(
                "cv2_pelvis", 12.0, (-0.07, 0.0, 0.0), (0.1, 0.09, 0.06, 0, 0, 0)
            ),
            BodyInertialSpec(
                "cv2_torso", 28.0, (-0.03, 0.35, 0.0), (1.5, 0.8, 1.4, 0, 0, 0)
            ),
            BodyInertialSpec(
                "cv2_head", 5.0, (0.0, 0.1, 0.0), (0.03, 0.02, 0.03, 0, 0, 0)
            ),
        )
    )


def test_track_b_inertials_parse_exactly(tmp_path: Path) -> None:
    """Body inertials come out of the .osim bit-for-bit."""
    specs = rtb.track_b_inertials_from_osim(_osim(tmp_path, _TB))
    by = {s.name: s for s in specs}
    assert by["pelvis"].mass_kg == 11.777
    assert by["pelvis"].mass_center_m == (-0.0707, 0.0, 0.0)
    assert by["patella_r"].inertia_kg_m2 == (2.87e-06, 1.311e-05, 1.311e-05, 0, 0, 0)
    with pytest.raises(ValueError):
        rtb.track_b_inertials_from_osim(tmp_path / "absent.osim")


def test_mass_inertia_delta_report_is_exact_and_publishes_unmapped(
    tmp_path: Path,
) -> None:
    """Deltas are exact differences and unmapped bodies are listed, not hidden."""
    tb = rtb.track_b_inertials_from_osim(_osim(tmp_path, _TB))
    cmap = {"pelvis": "cv2_pelvis", "torso": "cv2_torso"}
    rep = rtb.build_mass_inertia_delta_report(tb, _canonical(), cmap)
    seg = {s.track_b_body: s for s in rep.segments}
    p = seg["pelvis"]
    assert p.canonical_body == "cv2_pelvis"
    assert p.mass_delta_kg == 11.777 - 12.0
    assert p.mass_relative_delta == (11.777 - 12.0) / 12.0
    assert p.com_delta_m == (-0.0707 - -0.07, 0.0, 0.0)
    assert p.inertia_delta_kg_m2[0] == 0.1028 - 0.1
    assert p.inertia_relative_frobenius > 0.0
    assert rep.unmapped_track_b == ("patella_r",)
    assert rep.unmapped_canonical == ("cv2_head",)
    assert not rep.complete
    assert rep.total_mass_track_b_kg == 11.777 + 26.8266 + 0.0862
    assert rep.total_mass_canonical_kg == 12.0 + 28.0 + 5.0
    assert (
        rep.total_mass_delta_kg
        == rep.total_mass_track_b_kg - rep.total_mass_canonical_kg
    )


def test_identical_bodies_give_zero_delta_and_complete_report() -> None:
    """Mapping a model onto itself is a complete report with zero deltas."""
    cv2 = _canonical()
    ident = {s.name: s.name for s in cv2}
    rep = rtb.build_mass_inertia_delta_report(cv2, cv2, ident)
    assert rep.complete and rep.total_mass_delta_kg == 0.0
    for s in rep.segments:
        assert s.mass_delta_kg == 0.0 and s.com_delta_norm_m == 0.0
        assert s.inertia_delta_kg_m2 == (0.0,) * 6
        assert s.inertia_relative_frobenius == 0.0


def test_delta_report_rejects_invalid_body_maps() -> None:
    """Unknown bodies and non-injective maps are refused, not guessed."""
    cv2 = _canonical()
    for bad in (
        {"nope": "cv2_pelvis"},
        {"cv2_pelvis": "nope"},
        {"cv2_pelvis": "cv2_torso", "cv2_torso": "cv2_torso"},
        {},
    ):
        with pytest.raises(ValueError):
            rtb.build_mass_inertia_delta_report(cv2, cv2, bad)
    with pytest.raises(ValueError):
        rtb.build_mass_inertia_delta_report((), cv2, {"a": "b"})
    with pytest.raises(ValueError):
        rtb.build_mass_inertia_delta_report(
            (*cv2, cv2[0]), cv2, {"cv2_head": "cv2_head"}
        )


def test_published_toes_boundary_inertia_is_reported_not_repaired(
    tmp_path: Path,
) -> None:
    """Rajagopal2016 toes sit on Ixx + Izz == Iyy; the report flags, never fixes."""
    toes = ("toes_r", 0.2166, "0.0346 0.006 -0.0175", "0.0001 0.0011 0.001 0 0 0")
    tb = rtb.track_b_inertials_from_osim(_osim(tmp_path, (*_TB, toes)))
    by = {s.name: s for s in tb}
    assert by["toes_r"].inertia_kg_m2 == (0.0001, 0.0011, 0.001, 0.0, 0.0, 0.0)
    findings = rtb.inertia_physicality_findings(tb)
    assert len(findings) == 1 and findings[0].startswith("toes_r:")
    rep = rtb.build_mass_inertia_delta_report(tb, tb, {s.name: s.name for s in tb})
    assert rep.track_b_physicality_findings == findings
    assert not rep.complete


def test_segment_inertials_reject_non_finite_and_bad_shapes() -> None:
    """Raw segment records still refuse non-finite values and non-positive mass."""
    ok = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 0.0, 0.0, 0.0))
    for name, mass, com, inert in (
        ("", 1.0, *ok),
        ("b", 0.0, *ok),
        ("b", float("nan"), *ok),
        ("b", 1.0, (0.0, float("inf"), 0.0), ok[1]),
        ("b", 1.0, (0.0, 0.0), ok[1]),
    ):
        with pytest.raises(ValueError):
            rtb.SegmentInertials(name, mass, com, inert)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        rtb.segment_inertials_from_specs((object(),))  # type: ignore[arg-type]


def test_zero_canonical_inertia_publishes_undefined_relative_not_crash() -> None:
    """A zero canonical tensor leaves the relative term undefined and is flagged."""
    zero = rtb.SegmentInertials("cv2_zero", 1.0, (0.0, 0.0, 0.0), (0.0,) * 6)
    tb = rtb.SegmentInertials("tb", 1.5, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 0, 0, 0))
    rep = rtb.build_mass_inertia_delta_report((tb,), (zero,), {"tb": "cv2_zero"})
    seg = rep.segments[0]
    assert seg.inertia_relative_frobenius is None
    assert seg.inertia_delta_frobenius_kg_m2 == pytest.approx(3.0**0.5, abs=0.0)
    assert rep.canonical_physicality_findings[0].startswith("cv2_zero:")
    assert not rep.complete
