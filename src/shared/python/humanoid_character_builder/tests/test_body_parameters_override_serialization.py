"""Segment overrides must survive BodyParameters serialization.

Paired with Tools #6215 (finding group Tools #6206). ``to_dict()`` omitted
``segment_overrides``, so a mass, inertia, centre-of-mass or scale override
vanished on every save/load round trip, including presets written through
``save_preset_to_file``.

Imports go through ``src.shared.python`` so the test exercises this
repository's copy rather than the vendored Tools tree, which sits first on
the pytest ``pythonpath``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.shared.python.contracts import PreconditionError
from src.shared.python.humanoid_character_builder.core.body_parameters import (
    RGBA,
    BodyParameters,
    SegmentParameters,
    Vector3,
)
from src.shared.python.humanoid_character_builder.presets.loader import (
    load_preset_from_file,
    save_preset_to_file,
)

# Marked so the suite-marker CI lanes reach it; this testpath is otherwise
# excluded as an unmarked legacy suite (scripts/config/unrun_test_suite_exclusions.json).
pytestmark = pytest.mark.unit


def _overridden() -> BodyParameters:
    params = BodyParameters(height_m=1.8, mass_kg=82.0)
    params.set_segment_override(
        "left_thigh",
        SegmentParameters(
            scale=Vector3(1.1, 0.9, 1.0),
            mass_kg=9.5,
            inertia_override={"ixx": 0.12, "iyy": 0.12, "izz": 0.03},
            com_offset=Vector3(0.0, 0.01, -0.02),
            color=RGBA(0.1, 0.2, 0.3, 1.0),
            mesh_path="meshes/thigh.stl",
            collision_simplification=0.25,
        ),
    )
    params.set_segment_override("head", SegmentParameters(mass_kg=5.0))
    return params


def test_to_dict_round_trip_keeps_every_override() -> None:
    original = _overridden()

    restored = BodyParameters.from_dict(json.loads(json.dumps(original.to_dict())))

    assert restored.segment_overrides == original.segment_overrides


def test_round_trip_keeps_smplx_betas_alongside_overrides() -> None:
    original = _overridden()
    original.smplx_betas = [0.1, -0.2, 0.3]

    restored = BodyParameters.from_dict(json.loads(json.dumps(original.to_dict())))

    assert list(restored.smplx_betas or []) == [0.1, -0.2, 0.3]
    assert restored.segment_overrides == original.segment_overrides


@pytest.mark.parametrize("fmt", ["yaml", "json"])
def test_preset_file_round_trip_keeps_overrides(tmp_path: Path, fmt: str) -> None:
    path = tmp_path / f"preset.{fmt}"

    save_preset_to_file(_overridden(), path, format=fmt)
    restored = load_preset_from_file(path)

    assert restored.get_segment_params("left_thigh").mass_kg == 9.5
    assert restored.get_segment_params("left_thigh").inertia_override == {
        "ixx": 0.12,
        "iyy": 0.12,
        "izz": 0.03,
    }
    assert restored.get_segment_params("head").has_mass_override()


def test_dicts_without_overrides_still_load() -> None:
    data = BodyParameters().to_dict()
    del data["segment_overrides"]

    assert BodyParameters.from_dict(data).segment_overrides == {}


@pytest.mark.parametrize(
    ("override", "error", "message"),
    [
        ({"mass_kg": 1.0, "mas_kg": 2.0}, ValueError, "Unknown segment override"),
        ({"mass_kg": float("nan")}, PreconditionError, "mass_kg must be finite"),
        ({"inertia_override": {"ixx": float("inf")}}, PreconditionError, "ixx"),
        ({"scale": [1.0, 1.0]}, ValueError, "three components"),
    ],
)
def test_malformed_overrides_fail_closed(
    override: dict[str, object], error: type[Exception], message: str
) -> None:
    data = BodyParameters().to_dict()
    data["segment_overrides"] = {"left_thigh": override}

    with pytest.raises(error, match=message):
        BodyParameters.from_dict(data)


def test_segment_overrides_must_be_a_mapping() -> None:
    data = BodyParameters().to_dict()
    data["segment_overrides"] = [{"mass_kg": 1.0}]

    with pytest.raises(ValueError, match="segment_overrides must be a mapping"):
        BodyParameters.from_dict(data)
