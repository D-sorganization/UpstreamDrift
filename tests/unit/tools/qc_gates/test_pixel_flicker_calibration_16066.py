"""Calibration-integrity tests for the decoded-pixel flicker gate (#16066 PR 4).

The shipped ``src/config/qc_gates/pixel_flicker_roi.json`` is the calibration of
record: its ``purpose`` string claims the gate "is only certified for the kinds and
tolerance listed here" and that a stale file "fails loudly rather than being
ignored". Per-field validation cannot see a contradiction *between* fields, so this
module cross-checks the file against the code that consumes it:

* every declared kind must actually resolve to a :class:`GlyphKey`;
* the file's thresholds must be the numbers the audit really runs with;
* the file must declare the schema version the loader can actually read.

The kind list and the operative thresholds were unpinned on the previous head, which
listed six glyph kinds that ``GlyphKey.for_kind`` raises on and left the default audit
path reading the dataclass defaults instead of the calibration. The schema field was
read and thrown away, so a differently-shaped document loaded as if it were certified.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import src.tools.qc_gates.pixel_flicker_gate as gate
from src.shared.python.force_overlay.palette import FORCE_KIND_PALETTE
from src.tools.qc_gates.pixel_flicker_gate import (
    GlyphKey,
    audit_decoded_roi_flicker,
    load_calibration,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

BG_RGB = (18, 22, 28)
FG_RGB = (240, 80, 40)


def _arrow_frame(*, length: float = 36.0) -> np.ndarray:
    """A tail-centred synthetic arrow, keyed exactly by ``FG_RGB``."""
    frame = np.empty((120, 120, 3), dtype=np.uint8)
    frame[:, :] = BG_RGB
    yy, xx = np.mgrid[0:120, 0:120]
    rel_x, rel_y = xx - 60, yy - 60
    shaft = (np.abs(rel_x) <= length / 2) & (np.abs(rel_y) <= 2)
    head = (rel_x >= length / 2 - 10) & (rel_x <= length / 2) & (np.abs(rel_y) <= 8)
    frame[shaft | head] = FG_RGB
    return frame


def _clip(*, dropout_frame: int | None = None) -> list[np.ndarray]:
    """Five full frames, optionally with one glyph-free frame at ``dropout_frame``."""
    frame = _arrow_frame()
    blank = np.full((120, 120, 3), BG_RGB, dtype=np.uint8)
    frames = [frame.copy() for _ in range(5)]
    if dropout_frame is not None:
        frames[dropout_frame] = blank
    return frames


def _taper_clip() -> list[np.ndarray]:
    """A glyph shrinking through a blank frame and growing back: [317, 257, 0, 257, 317].

    Measured on this fixture inside ``ROI``. The flank/peak ratio is 0.811, which is
    above the shipped ``fade_ratio`` 0.6 and at or below 1.0, so this is the shape on
    which that threshold alone decides. A flat-sided blank could not show it: since
    #16101 the fade exemption also needs the sequence to taper, so a steady arrow is
    reported whatever ``fade_ratio`` says.
    """
    blank = np.full((120, 120, 3), BG_RGB, dtype=np.uint8)
    return [
        _arrow_frame(length=36.0),
        _arrow_frame(length=24.0),
        blank,
        _arrow_frame(length=24.0),
        _arrow_frame(length=36.0),
    ]


def _thresholds_over(**overrides: Any) -> dict[str, Any]:
    """The shipped threshold block with the named values replaced."""
    shipped = json.loads(gate.CALIBRATION_PATH.read_text(encoding="utf-8"))
    return {**shipped["thresholds"], **overrides}


ROI = {"g": (30, 30, 90, 90)}
KEY = GlyphKey(rgb=FG_RGB, tolerance=60.0)


def _write_calibration(tmp_path: Path, payload: dict[str, Any]) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "pixel_flicker_roi.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _payload(**overrides: Any) -> dict[str, Any]:
    """The shipped calibration with top-level sections replaced for a negative control.

    ``schema`` is carried verbatim from the shipped file: a control that differs from
    the real document in the clause under test *and* in its schema version dies on the
    schema guard first, so it would pass for the wrong reason.
    """
    shipped = json.loads(gate.CALIBRATION_PATH.read_text(encoding="utf-8"))
    merged: dict[str, Any] = {
        "schema": shipped["schema"],
        "glyph_key": dict(shipped["glyph_key"]),
        "thresholds": dict(shipped["thresholds"]),
    }
    merged.update(overrides)
    return merged


def test_every_declared_kind_resolves_to_a_glyph_key() -> None:
    """A kind listed as calibrated must be keyable, not just named.

    The previous head listed eleven kinds while ``FORCE_KIND_PALETTE`` carries seven;
    six of the eleven (lift, aerodynamic, friction, segment_weight, moment, marker)
    made ``key_for`` raise ``unknown wrench kind``, so the file certified glyphs the
    gate cannot isolate and a caller looping the calibrated kinds crashed.
    """
    cal = load_calibration()
    assert cal.kinds, "calibration declares no glyph kinds at all"
    for kind in cal.kinds:
        key = cal.key_for(kind)
        assert kind in FORCE_KIND_PALETTE, (
            f"{kind!r} is declared calibrated but is not a governed palette entry"
        )
        assert isinstance(key, GlyphKey)
        assert max(key.rgb) - min(key.rgb) >= gate.MIN_KEY_CHROMA_SPREAD


def test_calibration_kinds_are_a_subset_of_the_governed_palette() -> None:
    """The record and the palette cannot drift apart silently."""
    unknown = sorted(set(load_calibration().kinds) - set(FORCE_KIND_PALETTE))
    assert unknown == [], (
        f"calibration declares kinds the palette does not have: {unknown}"
    )


def test_load_calibration_refuses_a_kind_the_palette_cannot_supply(
    tmp_path: Path,
) -> None:
    """Fail loudly at load, not at first use, on an unkeyable kind."""
    payload = _payload(
        glyph_key={"tolerance": 60.0, "kinds": ["joint_reaction", "bogus"]}
    )
    with pytest.raises(ValueError, match="bogus"):
        load_calibration(_write_calibration(tmp_path, payload))


def test_load_calibration_refuses_an_achromatic_declared_kind(
    tmp_path: Path,
) -> None:
    """external #000000 is a real palette entry yet still cannot key a glyph."""
    payload = _payload(glyph_key={"tolerance": 60.0, "kinds": ["external"]})
    with pytest.raises(ValueError, match="external"):
        load_calibration(_write_calibration(tmp_path, payload))


def test_load_calibration_accepts_the_shipped_file() -> None:
    """Positive control: the guards above must not reject the file we ship."""
    cal = load_calibration()
    assert cal.thresholds.dropout_ratio == pytest.approx(0.25)
    assert cal.tolerance == pytest.approx(60.0)
    assert "joint_reaction" in cal.kinds


def test_load_calibration_refuses_an_empty_kind_list(tmp_path: Path) -> None:
    """A calibration that keys nothing certifies nothing."""
    payload = _payload(glyph_key={"tolerance": 60.0, "kinds": []})
    with pytest.raises(ValueError, match="at least one"):
        load_calibration(_write_calibration(tmp_path, payload))


def test_load_calibration_refuses_a_future_schema_version(tmp_path: Path) -> None:
    """A v2 document must not load as though it were the v1 layout.

    Measured on the previous head: ``load_calibration`` read ``payload["schema"]`` for
    nothing at all, so rewriting the field to ``...v2`` loaded unchanged. The damage is
    silent rather than loud — a v2 file that renames the threshold block loads every
    threshold as a ``FlickerThresholds`` default (a document carrying only
    ``thresholds={"fade_ratio": 1.0}`` came back with ``dropout_ratio=0.25``,
    ``min_glyph_px=12``, ...), i.e. the gate audits with numbers nobody measured.
    """
    payload = _payload(schema="upstreamdrift.qc.pixel_flicker_roi.v2")
    with pytest.raises(ValueError, match="schema"):
        load_calibration(_write_calibration(tmp_path, payload))


def test_load_calibration_refuses_a_schema_that_only_shares_the_v1_prefix(
    tmp_path: Path,
) -> None:
    """The pin is an exact string, not a prefix match.

    ``startswith("upstreamdrift.qc.pixel_flicker_roi.v1")`` accepts the two shapes a
    version bump actually produces — ``...v10`` and ``...v1-rc2`` both measured as
    loading on the previous head — while rejecting nothing useful.
    """
    for schema in (
        "upstreamdrift.qc.pixel_flicker_roi.v10",
        "upstreamdrift.qc.pixel_flicker_roi.v1-rc2",
        "upstreamdrift.qc.pixel_flicker_roi.v1.evil",
    ):
        payload = _payload(schema=schema)
        with pytest.raises(ValueError, match="schema"):
            load_calibration(_write_calibration(tmp_path / schema, payload))


def test_load_calibration_refuses_a_calibration_without_a_schema_field(
    tmp_path: Path,
) -> None:
    """An unversioned file is not the governed calibration either."""
    payload = {key: value for key, value in _payload().items() if key != "schema"}
    with pytest.raises(ValueError, match="schema"):
        load_calibration(_write_calibration(tmp_path, payload))


def test_pinned_schema_matches_the_shipped_calibration_file() -> None:
    """The code's pin and the data's declaration cannot drift apart.

    A pin that disagrees with the shipped file rejects the only calibration the gate
    is certified for, which reads as a broken checkout rather than a version mismatch.
    """
    shipped = json.loads(gate.CALIBRATION_PATH.read_text(encoding="utf-8"))
    assert shipped["schema"] == gate.CALIBRATION_SCHEMA


def test_load_calibration_reports_the_path_it_rejected(tmp_path: Path) -> None:
    """The refusal says which file, so a stale copy is findable from the error."""
    payload = _payload(schema="upstreamdrift.qc.pixel_flicker_roi.v2")
    path = _write_calibration(tmp_path, payload)
    with pytest.raises(ValueError, match=re.escape(str(path))):
        load_calibration(path)


def test_calibration_reproduce_commands_name_existing_targets() -> None:
    """The calibration must be reproducible from the instructions it ships.

    The file told callers to run ``python scripts/check_architecture_budget.py``, which
    does not exist - the script lives under ``scripts/ci/`` - so following the recorded
    reproduction path errored out immediately.
    """
    payload = json.loads(gate.CALIBRATION_PATH.read_text(encoding="utf-8"))
    repo_root = Path(gate.__file__).resolve().parents[3]
    assert payload["reproduce"], "calibration ships no reproduction command"
    for command in payload["reproduce"]:
        parts = command.split()
        assert parts[0] in {"python", "python3"}, command
        if parts[1] == "-m":
            continue
        assert (repo_root / parts[1]).exists(), (
            f"reproduce command targets a missing file: {command}"
        )


def test_default_audit_uses_the_thresholds_from_the_calibration_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The calibration file must be operative on the default path, not decorative.

    ``audit_decoded_roi_flicker`` fell back to ``FlickerThresholds()`` whenever the
    caller passed nothing, while the shipped JSON restated the same seven numbers, so
    every threshold in the file was dead data and re-measuring one changed nothing.

    ``fade_ratio`` is the discriminating knob. On ``_taper_clip`` the blank's own ratio
    is 0.0 and its neighbours are parallel and tapering, so the size test inside the
    fade exemption is the only clause left that can excuse it - and it excuses exactly
    when ``fade_ratio`` reaches 0.811. ``dropout_ratio`` cannot discriminate here because
    a fully blank frame reads ratio 0.0 against any positive threshold.
    """
    frames = _taper_clip()
    glyph = GlyphKey(rgb=FG_RGB, tolerance=60.0)

    monkeypatch.setattr(
        gate,
        "CALIBRATION_PATH",
        _write_calibration(
            tmp_path / "wide", _payload(thresholds=_thresholds_over(fade_ratio=1.0))
        ),
    )
    excused = audit_decoded_roi_flicker(frames, ROI, glyph=glyph)
    assert excused.passed is True, (
        f"the audit ignored the calibration's fade_ratio=1.0: {excused.summary}"
    )

    monkeypatch.setattr(
        gate,
        "CALIBRATION_PATH",
        _write_calibration(
            tmp_path / "tight", _payload(thresholds=_thresholds_over(fade_ratio=0.6))
        ),
    )
    caught = audit_decoded_roi_flicker(frames, ROI, glyph=glyph)
    assert caught.passed is False, (
        f"fade_ratio=0.6 must report the dropout the 1.0 calibration excused: {caught.summary}"
    )
    assert "coverage_dropout" in sorted({e.kind for e in caught.events})

    # No calibration value may re-open the direction clause: a flat-sided blank stays a
    # defect at fade_ratio=1.0, so the file cannot be used to switch the #16101 fix off.
    monkeypatch.setattr(
        gate,
        "CALIBRATION_PATH",
        _write_calibration(
            tmp_path / "flat", _payload(thresholds=_thresholds_over(fade_ratio=1.0))
        ),
    )
    flat = audit_decoded_roi_flicker(_clip(dropout_frame=2), ROI, glyph=glyph)
    assert flat.passed is False, (
        f"a steady arrow that blanks was excused again: {flat.summary}"
    )
