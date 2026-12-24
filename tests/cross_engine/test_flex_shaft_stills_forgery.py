"""R11 (#12691) forged-record tests for the native-still manifest gate.

Each case tampers with a copy of the committed manifest and runs the real gate
from ``test_flex_shaft_evidence_assets.py`` on it, which must reject it.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import Any

import pytest

from tests.cross_engine import test_flex_shaft_evidence_assets as gate

pytestmark = pytest.mark.unit

Manifest = dict[str, Any]
#: Each engine must have replayed the reference rollout coordinates, radians.
MAX_COORDINATE_ERROR_RAD = 1e-6


@pytest.fixture(scope="module")
def manifest() -> Manifest:
    return json.loads(gate.MANIFEST.read_text(encoding="utf-8"))


def _still(document: Manifest, engine: str) -> dict[str, Any]:
    return document["engines"][engine]["stills"][1]


def _forge_hash(document: Manifest) -> None:
    _still(document, "drake")["sha256"] = "0" * 64


def _forge_deflection(document: Manifest) -> None:
    _still(document, "drake")["deflection_m"][0] += 1e-5


def _forge_shaft_angle(document: Manifest) -> None:
    _still(document, "drake")["shaft_q_rad"][0] += 1e-3


def _drop_engine(document: Manifest) -> None:
    del document["engines"]["opensim"]


def _forge_sample_index(document: Manifest) -> None:
    _still(document, "pinocchio")["index"] += 1


@pytest.mark.parametrize(
    ("forge", "check"),
    [
        (_forge_hash, gate.test_stills_match_their_hashes_and_are_all_different),
        (_forge_deflection, gate.test_each_engine_rollout_shows_the_mujoco_deflection),
        (
            _forge_shaft_angle,
            gate.test_recorded_deflections_follow_from_the_recorded_shaft_angles,
        ),
        (_drop_engine, gate.test_every_chain_engine_has_native_stills_of_one_bundle),
        (
            _forge_sample_index,
            gate.test_samples_lie_in_the_impact_window_and_reach_impact,
        ),
    ],
    ids=["hash", "deflection", "shaft-angle", "dropped-engine", "sample-index"],
)
def test_gate_rejects_a_forged_manifest(
    manifest: Manifest,
    forge: Callable[[Manifest], None],
    check: Callable[[Manifest], None],
) -> None:
    forged = copy.deepcopy(manifest)
    forge(forged)
    with pytest.raises(AssertionError):
        check(forged)


def test_every_engine_replayed_the_reference_coordinates(manifest: Manifest) -> None:
    for name, entry in manifest["engines"].items():
        error = entry["max_coordinate_error_vs_reference_rad"]
        assert 0.0 <= error <= MAX_COORDINATE_ERROR_RAD, name
