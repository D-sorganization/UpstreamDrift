"""Characterization of the full-body spec builder ``main`` (#15029).

OpenSim parsing, the leg extension and spec derivation are replaced by recorders, so
these tests pin what ``main`` computes itself (pelvis alignment, contact spec, marker
attachments) and every field of the build receipt for synthetic inputs.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching.tour_capture_contract import MARKER_SEGMENTS

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT = _ROOT / "docs/development/full_body_models/build_full_body_spec.py"
_GOLDEN = Path(__file__).with_name("fixtures") / "build_full_body_spec_driver.json"
# The first label of each segment is left out of the candidate: it attaches through a
# sibling. Leg labels never appear in the candidate.
_DROPPED = {labels[0] for labels in MARKER_SEGMENTS.values()}
_LEGS = {*MARKER_SEGMENTS["left_leg"], *MARKER_SEGMENTS["right_leg"]}


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_fb_spec_driver", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their defining module
    spec.loader.exec_module(module)
    return module


def _candidate() -> dict[str, Any]:
    labels, bodies, offsets = [], [], []
    for segment, members in MARKER_SEGMENTS.items():
        for k, label in enumerate(members):
            if label in _LEGS or (label in _DROPPED and segment != "pelvis"):
                continue
            labels.append(label)
            bodies.append("Hip" if segment == "pelvis" else f"{segment}_body")
            offsets.append([0.01 * k, 0.02 * len(label), -0.03 + 0.005 * k])
    return {
        "marker_labels": labels,
        "marker_bodies": bodies,
        "marker_offsets_m": offsets,
        "source_sha256": "c" * 64,
    }


def _os3(candidate: dict[str, Any]) -> dict[str, Any]:
    c, s = 0.8, 0.6  # exact rotation: input file digests must not depend on libm
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    offsets = {}
    for label, point in zip(
        candidate["marker_labels"], candidate["marker_offsets_m"], strict=True
    ):
        if label.startswith("Waist"):
            moved = rotation.T @ (np.asarray(point) - [0.1, 0.0, 0.05])
            shifted = moved + 1e-4 * len(label)
            offsets[label] = {"offset_m": [round(float(v), 9) for v in shifted]}
    return {"offsets": offsets}


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 10)
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_round(v) for v in value]
    return value


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    log: list[Any] = []
    driver = _load()
    candidate = _candidate()
    hip = np.eye(4)
    hip[:3, 3] = [0.0, 0.02, -0.01]
    inputs = {
        "upper": {
            "frames": [{"name": "Hip", "body": "LowerTorso", "placement": hip.tolist()}]
        },
        "candidate": candidate,
        "os3": _os3(candidate),
    }
    paths = {}
    for name, payload in inputs.items():
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(payload))
    paths["osim"] = tmp_path / "model.osim"
    paths["osim"].write_text("<OpenSimDocument/>")

    def fake_read_osim(path: Path) -> tuple[str, str]:
        log.append(("read_osim", path.name))
        return "B", "J"

    def fake_leg_extension(bodies: Any, joints: Any, body: str, placement: Any) -> Any:
        log.append(
            ("leg_extension", bodies, joints, body, np.asarray(placement).tolist())
        )
        return "extension", ["note one", "note two"]

    def fake_derive(
        upper: Any, extension: Any, contact: Any, markers: Any, **kw: Any
    ) -> Any:
        shown = {k: dataclasses.asdict(v) for k, v in markers.items()}
        log.append(("derive", upper["frames"][0]["name"], extension, kw))
        log.append(("contact", dataclasses.asdict(contact)))
        log.append(("markers", shown))
        return {
            "coordinate_order": ["a", "b", "c"],
            "bodies": {"x": 1, "y": 2},
            "joints": {"j": 1},
            "marker_attachments": shown,
        }

    def fake_save(document: Any, path: Path) -> Path:
        path.write_text(json.dumps(document, sort_keys=True))
        log.append(("save", path.name))
        return path

    for name, fake in (
        ("read_osim", fake_read_osim),
        ("leg_extension", fake_leg_extension),
        ("derive_full_body_spec", fake_derive),
        ("save_full_body_spec", fake_save),
    ):
        monkeypatch.setattr(driver, name, fake)
    out = tmp_path / "out"
    argv = ["build", "--upper", str(paths["upper"]), "--osim", str(paths["osim"])]
    argv += ["--native-candidate", str(paths["candidate"]), "--os3-receipt"]
    monkeypatch.setattr(sys, "argv", [*argv, str(paths["os3"]), "--output", str(out)])
    assert driver.main() == 0
    receipt = json.loads((out / "build_receipt_v2.json").read_text())
    # Input keys are temporary paths; the script's own digest changes with any edit.
    receipt["inputs"] = {
        Path(key).name: ("<script>" if Path(key).name == _SCRIPT.name else value)
        for key, value in receipt["inputs"].items()
    }
    return _round(json.loads(json.dumps({"log": log, "receipt": receipt})))


def test_main_builds_the_spec_and_writes_the_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every derived input and receipt field is unchanged by the budget split."""
    observed = _run(tmp_path, monkeypatch)
    assert observed == json.loads(_GOLDEN.read_text(encoding="utf-8"))


def test_waist_markers_off_the_hip_frame_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A waist marker attached to any body but ``Hip`` fails before any build step."""
    original = _candidate

    def moved() -> dict[str, Any]:
        candidate = original()
        candidate["marker_bodies"][candidate["marker_labels"].index("WaistLeft")] = (
            "Torso"
        )
        return candidate

    monkeypatch.setattr(sys.modules[__name__], "_candidate", moved)
    with pytest.raises(ValueError, match="native Hip frame"):
        _run(tmp_path, monkeypatch)
