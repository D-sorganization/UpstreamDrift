"""One golfer avatar file drives physics and render, reproducibly (#18282, #18449).

All values are synthetic; real golfer parameter files never enter the repository.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.humanoid_character_builder import avatar_file
from src.shared.python.model_appearance.golfer_model_versions import (
    current_golfer_model,
)
from src.shared.python.model_appearance.schema import (
    appearance_path_for,
    load_appearance,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]


def _avatar(**changes: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema_version": "golfer-avatar-v1",
        "golfer_id": "golfer_a",
        "build": {"stature_m": 1.82, "mass_kg": 82.0, "arm_scale": 1.02},
        "appearance": {
            "skin_tone": "#b07a55",
            "top_color": "#1f4e8c",
            "bottom_color": "#222222",
            "glove": "lead",
            "body_build": 0.2,
            "head": {"cap_style": "baseball_cap", "facial_hair": "short_beard"},
        },
    }
    return data | changes


def _write(folder: Path, data: dict[str, Any]) -> Path:
    path = folder / "avatar.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_one_file_yields_build_and_appearance() -> None:
    avatar = avatar_file.parse_avatar(_avatar())

    assert avatar.golfer_id == "golfer_a"
    assert avatar.build.stature_m == 1.82
    assert avatar.build.arm_scale == 1.02
    assert avatar.appearance["glove"] == "lead"
    assert avatar.appearance["head"]["cap_style"] == "baseball_cap"
    assert avatar.appearance["head"]["facial_hair"] == "short_beard"


@pytest.mark.parametrize("golfer_id", ["golfer_b", "golfer_7", "golfer_0042"])
def test_generic_golfer_ids_are_accepted(golfer_id: str) -> None:
    assert avatar_file.parse_avatar(_avatar(golfer_id=golfer_id))


@pytest.mark.parametrize(
    "golfer_id",
    ["jane_doe", "golfer_jane", "golfer_", "../golfer_a", "golfer_a\n", 7],
)
def test_ids_that_could_name_a_person_are_refused(golfer_id: object) -> None:
    with pytest.raises(ValueError, match="golfer_id"):
        avatar_file.parse_avatar(_avatar(golfer_id=golfer_id))


@pytest.mark.parametrize(
    "appearance",
    [
        {"head": {"morph": {"jaw": 0.1}}},
        {"head": {"detail": {"nose_curve": 0.5}}},
        {"head": {"age_detail": 0.5}},
        {"materials": {}},
        {"segments": []},
        {"photo": "face.png"},
    ],
)
def test_face_likeness_and_unlisted_fields_are_refused(
    appearance: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="appearance"):
        avatar_file.parse_avatar(_avatar(appearance=appearance))


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": "golfer-avatar-v0"},
        {"name": "x"},
        {"build": {"stature_m": 1.8}},
        {"build": {"stature_m": 1.8, "mass_kg": 80.0, "height": 1}},
        {"build": {"stature_m": 9.0, "mass_kg": 80.0}},
        {"build": []},
        {"appearance": {"clothing": "no_such_preset"}},
        {"appearance": {"head": []}},
        {"appearance": {"clothing": []}},
        {"appearance": {"clothing": {}}},
        {"appearance": {"head": {"cap_style": []}}},
    ],
)
def test_malformed_files_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        avatar_file.parse_avatar(_avatar(**changes))


def test_export_is_byte_identical_and_hash_locked(tmp_path: Path) -> None:
    source = _write(tmp_path, _avatar())

    first = avatar_file.export_avatar(source, tmp_path / "one")
    second = avatar_file.export_avatar(source, tmp_path / "two")

    names = sorted(p.name for p in first.parent.iterdir())
    assert names == [
        "golfer_a.appearance.json",
        "golfer_a.avatar.lock.json",
        "golfer_a.json",
    ]
    for name in names:
        assert (first.parent / name).read_bytes() == (second.parent / name).read_bytes()
    lock = json.loads(first.read_text(encoding="utf-8"))
    spec = first.parent / "golfer_a.json"
    sidecar = appearance_path_for(spec)
    assert lock["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert lock["spec_sha256"] == hashlib.sha256(spec.read_bytes()).hexdigest()
    assert lock["appearance_sha256"] == hashlib.sha256(sidecar.read_bytes()).hexdigest()
    # The render sidecar is bound to the physics spec built from the same file.
    assert load_appearance(sidecar).spec_sha256 == lock["spec_sha256"]
    assert json.loads(spec.read_bytes())["subject"]["stature_m"] == 1.82
    # Drawn as the current golfer, never the deprecated capsule/loft fallback.
    subject = json.loads(spec.read_bytes())["subject"]
    current = current_golfer_model()
    assert subject["hand_visual_backend"] == current.hand_visual_backend
    assert subject["body_visual_backend"] == current.body_visual_backend


def test_export_refuses_a_folder_inside_the_repository(tmp_path: Path) -> None:
    source = _write(tmp_path, _avatar())
    inside = REPO_ROOT / "avatar_out_must_not_exist"

    with pytest.raises(ValueError, match="outside the repository"):
        avatar_file.export_avatar(source, inside)

    assert not inside.exists()


def test_tracked_example_stays_valid() -> None:
    avatar = avatar_file.load_avatar(avatar_file.EXAMPLE_FILE)

    assert avatar.golfer_id == "golfer_a"


def test_cli_exports_and_reports_refusals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = _write(tmp_path, _avatar())

    assert avatar_file.main([str(good), "--out", str(tmp_path / "out")]) == 0
    assert "golfer_a.avatar.lock.json" in capsys.readouterr().out

    bad = _write(tmp_path, _avatar(golfer_id="jane_doe"))
    assert avatar_file.main([str(bad), "--out", str(tmp_path / "out")]) == 2
    assert "golfer_id" in capsys.readouterr().err
