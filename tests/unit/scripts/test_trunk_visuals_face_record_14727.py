"""#14727: the trunk-stills receipt states the face of the swing it renders.

``receipt.json`` beside the HRG-D3 stills records PNG hashes, event frames and a
spec hash, but nothing about the clubface — the one quantity #14727 exists for.
The renderer therefore has to measure it from the bundle it rendered and write
it into the receipt, and the committed evidence has to carry that record so a
reader of the stills can tell an observed face from an unobserved roll without
re-running FK by hand.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "docs/development/full_body_models/evidence/trunk_visuals"
RECEIPT = EVIDENCE / "receipt.json"
BUNDLE = EVIDENCE / "driver_v2_bundle.npz"
EVENTS = ("address", "top", "impact")


def _renderer():
    name = "render_trunk_visuals_evidence"
    if name in sys.modules:
        return sys.modules[name]
    path = EVIDENCE / "render_trunk_visuals_evidence.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _fake_measure(spec_bytes: bytes, time_s, q):  # noqa: ANN001, ANN201
    """A linear face sweep: sample ``k`` reads ``k`` degrees open."""
    return np.asarray(time_s, dtype=float) * 1000.0


def test_the_record_names_the_bundle_and_spec_the_angles_came_from() -> None:
    renderer = _renderer()

    record = renderer.face_record(
        BUNDLE,
        {"address": 0, "impact": 4},
        stills_spec_sha256="a" * 64,
        measure=_fake_measure,
    )

    assert record["bundle"] == BUNDLE.name
    assert record["bundle_sha256"] == hashlib.sha256(BUNDLE.read_bytes()).hexdigest()
    assert record["stills_spec_sha256"] == "a" * 64
    assert record["per_event_deg"] == {"address": 0.0, "impact": 4.0}


def test_an_impact_angle_is_taken_at_the_impact_sample() -> None:
    renderer = _renderer()
    record = renderer.face_record(
        BUNDLE,
        {"address": 0, "impact": 4},
        stills_spec_sha256="a" * 64,
        measure=_fake_measure,
    )

    assert record["baseline"]["impact_time_s"] == pytest.approx(0.004)
    assert record["baseline"]["impact_deg"] == pytest.approx(4.0)


def test_stills_on_another_spec_are_flagged_rather_than_silently_labelled() -> None:
    """The committed stills predate the recalibrated bundle; say so in data."""
    from src.shared.python.motion_matching.same_input import InputBundle

    renderer = _renderer()
    same = InputBundle.load(BUNDLE).spec_sha256

    other = renderer.face_record(
        BUNDLE,
        {"address": 0},
        stills_spec_sha256="f" * 64,
        measure=_fake_measure,
    )
    matched = renderer.face_record(
        BUNDLE, {"address": 0}, stills_spec_sha256=same, measure=_fake_measure
    )

    assert other["stills_match_bundle"] is False
    assert other["note"]
    assert matched["stills_match_bundle"] is True
    assert matched["bundle_spec_sha256"] == same


def test_an_unobserved_event_is_recorded_as_none_not_zero() -> None:
    renderer = _renderer()

    def unobservable(spec_bytes, time_s, q):  # noqa: ANN001, ANN201
        return np.full(len(time_s), np.nan)

    record = renderer.face_record(
        BUNDLE,
        {"address": 0, "impact": 4},
        stills_spec_sha256="a" * 64,
        measure=unobservable,
    )

    assert record["face_observable"] is False
    assert record["per_event_deg"] == {"address": None, "impact": None}
    assert record["baseline"]["impact_deg"] is None


def test_writing_the_receipt_includes_the_face_record(tmp_path, monkeypatch) -> None:
    renderer = _renderer()
    out = tmp_path / "render_out"
    out.mkdir()
    manifest = out / "manifest.json"
    stills = [{"event": e, "view": "face_on", "file": f"{e}.png"} for e in EVENTS]
    manifest.write_text(json.dumps({"command": "cmd", "stills": stills}), "utf-8")
    for row in stills:
        (out / row["file"]).write_bytes(row["event"].encode())
    monkeypatch.setattr(renderer, "OUT", out)
    monkeypatch.setattr(renderer, "EVIDENCE", tmp_path)
    written = tmp_path / "receipt.json"
    monkeypatch.setattr(renderer, "RECEIPT", written)

    renderer._write_receipt(
        manifest,
        "b" * 64,
        {"address": 0, "top": 1, "impact": 2},
        face={"per_event_deg": {"address": 1.0, "top": 2.0, "impact": 3.0}},
    )

    body = json.loads(written.read_text(encoding="utf-8"))
    assert body["face"]["per_event_deg"]["impact"] == 3.0
    assert set(body["stills_sha256"]) == set(EVENTS)


def test_the_committed_stills_receipt_discloses_its_face() -> None:
    """The shipped evidence must state the face it renders, not leave it to be
    measured by hand (the defect that opened #14727)."""
    body = json.loads(RECEIPT.read_text(encoding="utf-8"))

    assert set(body["face"]["per_event_deg"]) == set(EVENTS)
    assert body["face"]["bundle"] == BUNDLE.name
    assert (
        body["face"]["bundle_sha256"] == hashlib.sha256(BUNDLE.read_bytes()).hexdigest()
    )


@pytest.mark.requires_mujoco
def test_the_committed_face_angles_are_reproducible_from_the_bundle() -> None:
    """Receipt angles are a measurement of ``driver_v2_bundle.npz``, so anyone
    can re-derive them; a hand-edited number fails here."""
    mujoco = pytest.importorskip("mujoco")
    assert mujoco is not None
    renderer = _renderer()

    measured = renderer.face_record(
        BUNDLE,
        json.loads(RECEIPT.read_text(encoding="utf-8"))["event_frames"],
        stills_spec_sha256=json.loads(RECEIPT.read_text(encoding="utf-8"))[
            "spec_sha256"
        ],
    )
    body = json.loads(RECEIPT.read_text(encoding="utf-8"))

    assert measured["per_event_deg"] == pytest.approx(
        {k: v for k, v in body["face"]["per_event_deg"].items() if v is not None}
    )
    assert measured["face_observable"] == body["face"]["face_observable"]
