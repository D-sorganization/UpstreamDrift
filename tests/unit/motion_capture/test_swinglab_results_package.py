"""Synthetic checks for the versioned SwingLab results package (#18540)."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.motion_capture.swinglab_viewer import results_export, results_package as rp
from src.shared.python.motion_matching.same_input import InputBundle

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
ENGINE = {"name": "mujoco", "version": "3.3.7"}
INPUT = {"name": "capture.rw3", "sha256": "b" * 64}
MODEL = {"id": "v2", "version": "1", "coupling": "coupled", "sha256": "a" * 64}
ARGS: dict[str, Any] = {
    "frames": 2,
    "rate_hz": 240.0,
    "engine": ENGINE,
    "inputs": [INPUT],
}
ORDER = ("TranslationInputX", "JointA", "JointB")
SPEC = json.dumps({"coordinate_order": list(ORDER)}).encode()
CD = {"operation": "central_difference", "derivative": True}
FILT = {"type": "butterworth", "cutoff_hz": 12.0, "order": 4}
parse, export = rp.parse_results_package, rp.export_results_package
Err, Missing, Schema = (
    rp.ResultsPackageError,
    rp.MissingInputError,
    rp.UnsupportedSchemaError,
)


def rec(n: str, q: str, p: str, v: Any, unit: str | None = "N", **kw: Any):
    return dict(
        name=n, quantity=q, definition=n, unit=unit, provenance=p, values=v, **kw
    )


def pkg(**kw: Any) -> dict[str, Any]:
    channels = kw.pop(
        "channels", [rec("speed", "speed", "recorded", [1.0, None], "m/s")]
    )
    return export(**{**ARGS, "channels": channels, **kw})


def enc(doc: dict[str, Any]) -> str:
    return json.dumps(doc, allow_nan=False, separators=(",", ":"))


def fails(exc: type[Exception], match: str, call: Any, *args: Any, **kw: Any) -> None:
    with pytest.raises(exc, match=match):
        call(*args, **kw)


def bundle(path: Path) -> Path:
    q, v = np.arange(15.0).reshape(5, 3) / 7, -np.arange(15.0).reshape(5, 3) / 11
    tau = np.arange(12.0).reshape(4, 3) / 5 - 1
    InputBundle(SPEC, ORDER, 0.002, q[0], v[0], tau, q, v, "mujoco").save(path)
    return path


SPEED = rec("speed", "speed", "recorded", [1.0, None], "m/s")
TORQUE = rec("joint_torque.hip", "joint_torque", "model-fit", [1.0, None], "N m")
POWER = rec("joint_power.hip", "joint_power", "model-fit", [1.0, None], "W")
ZTCF = rec("ztcf_force", "ztcf_force", "model-fit", [1.0, None], "N")
DERIVED = rec(
    "accel", "club_accel", "derived-exact", [1.0, 2.0], "m/s^2", derivation=CD
)
NO_CUT = DERIVED | {"derivation": CD | {"filter": FILT | {"cutoff_hz": None}}}
SMOOTH = DERIVED | {"derivation": {"operation": "s", "derivative": False}}
SMOOTH["derivation"]["filter"] = FILT
SAY_RECORDED = TORQUE | {"provenance": "recorded"}
SAY_DERIVED = POWER | {"provenance": "derived-exact"}
BAD_VER = MODEL | {"version": "unknown"}
BAD_COUP = MODEL | {"coupling": "half"}
BAD = [
    (Missing, "model id", {"channels": [TORQUE]}),
    (Err, "Estimated", {"channels": [SAY_RECORDED], "model": MODEL}),
    (Missing, "model version", {"channels": [TORQUE], "model": BAD_VER}),
    (Err, "coupling", {"channels": [TORQUE], "model": BAD_COUP}),
    (Err, "Estimated", {"channels": [SAY_DERIVED]}),
    (Err, "non_additive", {"channels": [ZTCF], "model": MODEL}),
    (Missing, "filter", {"channels": [DERIVED]}),
    (Missing, "cutoff", {"channels": [NO_CUT]}),
    (Err, "Estimated", {"channels": [SMOOTH]}),
    (Err, "quality", {"channels": [SPEED | {"quality_flags": ["X"]}]}),
    (Err, "status", {"channels": [SPEED | {"source_status": [0, 4]}]}),
    (Err, "frames", {"channels": [SPEED | {"values": [1.0]}]}),
    (Missing, "engine version", {"engine": ENGINE | {"version": "unknown"}}),
    (Missing, "engine name", {"engine": ENGINE | {"name": ""}}),
    (Missing, "input", {"inputs": []}),
    (Missing, "input hash", {"inputs": [{"name": "x", "sha256": "bad"}]}),
    (Missing, "input name", {"inputs": [{"name": "", "sha256": "b" * 64}]}),
]


@pytest.mark.parametrize("exc,match,kw", BAD)
def test_exporter_names_or_rejects_bad_statements(
    exc: type[Exception], match: str, kw: dict[str, Any]
) -> None:
    fails(exc, match, pkg, **kw)


def test_recorded_round_trip_hash_tamper_and_schema() -> None:
    values = [0.0, -0.0, 1.0, 1 / 3, 0.1, 5e-324, 1.7976931348623157e308, None, None]
    flags, status = ["PRIOR_DRIVEN"], [0, 0, 0, 0, 0, 0, 0, 2, 3]
    channel = SPEED | {
        "values": values,
        "quality_flags": flags,
        "source_status": status,
    }
    doc = pkg(frames=9, channels=[channel])
    text = enc(doc)
    loaded = parse(text)
    assert rp.verify_content_hash(loaded) and loaded == doc
    assert list(rp.PROVENANCE_LABELS) == ["recorded", "derived-exact", "model-fit"]
    assert list(rp.PROVENANCE_LABELS.values()) == [
        "Recorded",
        "Calculated",
        "Estimated",
    ]
    assert list(rp.STATUS_LEGEND.items()) == [
        (0, "tracked"),
        (1, "gap-filled"),
        (2, "unfilled short gap"),
        (3, "dropout"),
    ]
    got = loaded["channels"][0]
    assert got["values"][7:] == [None, None] and ",null,null]" in text
    for before, after in zip(values[:7], got["values"][:7], strict=True):
        assert struct.pack(">d", before) == struct.pack(">d", after)
    assert got["quality_flags"] == flags and got["source_status"] == status
    base = pkg(channels=[SPEED | {"values": [0.0, 2.5]}])
    for key, value in (("values", [-0.0, 2.5]), ("unit", "km/h")):
        tampered = json.loads(enc(base))
        tampered["channels"][0][key] = value
        assert not rp.verify_content_hash(parse(json.dumps(tampered)))
    for bad in ("swinglab-results/2.0.0", "swinglab-results/10.1.0", "other/1.0.0"):
        fails(Schema, "schema", parse, enc(doc | {"schema": bad}))
    bumped = parse(enc(doc | {"schema": "swinglab-results/1.9.0"}))
    assert bumped["schema"] == "swinglab-results/1.9.0"
    assert not rp.verify_content_hash(bumped)
    fails(Err, "malformed", parse, enc(doc | {"schema": "s/one"}))


def test_valid_calculated_estimated_and_non_additive_channels() -> None:
    model = pkg(channels=[TORQUE], model=MODEL)
    assert model["channels"][0]["model"] == MODEL
    assert model["channels"][0]["provenance"] == "model-fit"
    calc = DERIVED | {"derivation": CD | {"filter": FILT}}
    derived = pkg(channels=[calc])["channels"][0]
    assert derived["provenance"] == "derived-exact" and derived["model"] is None
    assert derived["derivation"]["filter"] == FILT
    ztcf = pkg(channels=[ZTCF | {"non_additive": True}], model=MODEL)["channels"][0]
    assert ztcf["non_additive"] is True and ztcf["model"] == MODEL


def test_parse_refuses_cleared_non_additive_and_wrong_legend() -> None:
    doc = pkg(channels=[ZTCF | {"non_additive": True}], model=MODEL)
    cleared = doc | {"channels": [doc["channels"][0] | {"non_additive": False}]}
    fails(Err, "non_additive", parse, enc(cleared))
    bad_legend = pkg() | {"status_legend": rp.LEGEND_JSON | {"1": "filled"}}
    fails(Err, "legend", parse, enc(bad_legend))


def test_engine_bundle_export_round_trips_with_extra_series(tmp_path: Path) -> None:
    src, out = bundle(tmp_path / "run.npz"), tmp_path / "results.json"
    grf = rec("grf.x", "ground_reaction_force", "model-fit", [0.0, 1.0, None, 3.0, 4.0])
    ztcf = grf | {"name": "ztcf.x", "quantity": "ztcf_force", "non_additive": True}
    doc = results_export.export_from_bundle(
        src,
        out,
        engine_version="3.3.7",
        model_id="v2",
        model_version="1",
        coupling="coupled",
        extra_channels=[grf, ztcf],
    )
    loaded = parse(out.read_text(encoding="utf-8"))
    assert loaded == doc and rp.verify_content_hash(loaded)
    assert loaded["clock"] == {"frames": 5, "rate_hz": 500.0}
    assert loaded["engine"] == ENGINE
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    assert loaded["inputs"] == [{"name": "run.npz", "sha256": digest}]
    assert loaded["model"] == MODEL | {"sha256": hashlib.sha256(SPEC).hexdigest()}
    by = {c["name"]: c for c in loaded["channels"]}
    assert len(by) == 14
    book = InputBundle.load(src)
    assert by["joint_torque.JointA"]["values"][-1] is None
    assert by["joint_power.JointB"]["values"][-1] is None
    torque = np.array(by["joint_torque.JointA"]["values"][:-1])
    assert np.array_equal(torque, book.efforts[:, 1])
    power = np.array(by["joint_power.JointB"]["values"][:-1])
    assert np.array_equal(power, book.efforts[:, 2] * book.reference_v[:-1, 2])
    assert by["joint_angle.JointB"]["values"] == book.reference_q[:, 2].tolist()
    assert by["joint_angle.JointB"]["unit"] is None
    assert by["joint_torque.JointA"]["unit"] == "N m"
    assert by["joint_torque.JointA"]["model"] == loaded["model"]
    assert by["ztcf.x"]["non_additive"] is True
    assert by["grf.x"]["non_additive"] is False
    fails(
        FileExistsError,
        "",
        results_export.export_from_bundle,
        src,
        out,
        engine_version="3",
        model_id="m",
        model_version="1",
    )


@pytest.mark.parametrize(
    "change,words",
    [
        ({"engine_version": None}, "engine version"),
        ({"engine_version": "unknown"}, "engine version"),
        ({"model_id": ""}, "model id"),
        ({"model_version": None}, "model version"),
    ],
)
def test_bundle_export_names_missing_inputs(
    tmp_path: Path, change: dict[str, Any], words: str
) -> None:
    src, out = bundle(tmp_path / "run.npz"), tmp_path / "out.json"
    args = {"engine_version": "3.3.7", "model_id": "m", "model_version": "1", **change}
    fails(Missing, words, results_export.export_from_bundle, src, out, **args)
    assert not out.exists()
