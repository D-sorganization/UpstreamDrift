"""Compiled MuJoCo club bodies must carry the club, not the welded hands.

The full-body-v1 specification welds the ``LHand``/``LHandStandoff``/``RHand``
solids into the same rigid body as the club (``...Club/Clubface Vector``), so a
plain MJCF export reports the hands' mass inside the club subtree. Epic #16082
Brick Lane B (PR #16091) measured that on the pinned Tiger Woods 2000 model:
``body_subtreemass[club] == 1.346757979 kg`` against a sourced club of 0.313 kg.

These tests pin the corrected export (``club_hand_partition=True``) and restate
the acceptance criteria of PR #16091's ``verify_driver`` gate for the Titleist
Titanium 975D / True Temper Dynamic Gold X100 build. ``verify_driver`` itself
lives on the still-unmerged ``scripts/export_player_models.py`` head of #16091,
so its checks are restated here against the same sourced numbers.
"""

from __future__ import annotations

import copy
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
    export_full_body_mjcf,
)
from src.shared.python.biomechanics.club_inertia_partition import (
    HAND_PARTITION_BODY,
    is_hand_solid,
)
from src.shared.python.model_appearance.club_assembly import CLUB_BODY_SUFFIX
from src.shared.python.motion_matching import club_models
from src.shared.python.motion_matching.club_models import apply_club
from src.shared.python.motion_matching.club_shaft_chain import build_shaft_chain

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
ARCHIVE = ROOT / "assets/player_models/player-models.zip"
GATES = ROOT / "src/config/tiger_2000_scorecard_gates.json"
PINNED_SPEC = "sized/tiger_woods/model.json"
PINNED_XML = "sized/tiger_woods/model.xml"

#: PR #16091's src/config/tiger_2000_driver_spec.json, restated here so this
#: lane's acceptance is checkable before that branch merges.
GATE_LENGTH_M = 1.1049
GATE_LENGTH_TOL_M = 0.00635
GATE_METADATA_MASS_TOL_KG = 0.005
GATE_X100_RAW_MASS_KG = 0.130
GATE_X100_RAW_LENGTH_M = 1.016
GATE_DENSITY_TOL = 0.10
#: The welded-hand mass the v1 club body absorbs (LHand + LHandStandoff + RHand).
MERGED_HAND_MASS_KG = 1.1082715706945232
#: MuJoCo reports the same inertia distribution to a few ulps across the split.
MASS_MATRIX_TOL = 1e-12


def _club_body(spec: dict[str, Any]) -> dict[str, Any]:
    return next(b for b in spec["bodies"] if str(b["name"]).endswith(CLUB_BODY_SUFFIX))


def _export(spec: dict[str, Any], **kwargs: bool) -> str:
    xml, _ = export_full_body_mjcf(json.dumps(spec, indent=2).encode(), **kwargs)
    return xml


def _compile(xml: str):
    import mujoco

    return mujoco.MjModel.from_xml_string(xml)


def _club_subtree_ids(model) -> list[int]:
    """PR #16091 ``_club_body_ids``: the club root plus every descendant."""
    roots = [
        b for b in range(model.nbody) if model.body(b).name.endswith(CLUB_BODY_SUFFIX)
    ]
    assert len(roots) == 1, f"expected one club root body, found {len(roots)}"
    ids = list(roots)
    for body in range(model.nbody):
        if model.body_parentid[body] in ids and body not in ids:
            ids.append(body)
    return ids


def _compiled_shaft_span_m(xml: str) -> float:
    """Distance along the compiled shaft stations the density gate measures.

    Playing length is this span plus the grip. No stations means the compiler
    has not placed the sourced shaft, so the length check fails closed.
    """
    import mujoco

    model = _compile(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    links = sorted(
        (b for b in _club_subtree_ids(model) if "Shaft Link" in model.body(b).name),
        key=lambda b: model.body(b).name,
    )
    assert len(links) >= 2, "compiled 975D shaft has no stations"
    return float(
        sum(
            np.linalg.norm(data.xpos[nxt] - data.xpos[body])
            for body, nxt in zip(links, links[1:], strict=False)
        )
    )


def _measure_club(xml: str) -> dict[str, Any]:
    """PR #16091 ``measure_club``: club mass/COM/inertia from compiled MuJoCo.

    ``shaft_linear_density_kg_m`` is ``None`` for a rigid-shaft spec: the gate
    derives it from the flexible-shaft link bodies, which such a model lacks.
    """
    import mujoco

    model = _compile(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ids = _club_subtree_ids(model)
    mass = float(sum(model.body_mass[b] for b in ids))
    com = sum(model.body_mass[b] * data.xipos[b] for b in ids) / mass
    inertia = np.zeros((3, 3))
    for b in ids:
        rot = data.ximat[b].reshape(3, 3)
        r = data.xipos[b] - com
        inertia += rot @ np.diag(model.body_inertia[b]) @ rot.T
        inertia += model.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
    root_rot = data.xmat[ids[0]].reshape(3, 3)
    links = sorted(
        (b for b in ids if "Shaft Link" in model.body(b).name),
        key=lambda b: model.body(b).name,
    )
    spans = [
        np.linalg.norm(data.xpos[n] - data.xpos[b])
        for b, n in zip(links, links[1:], strict=False)
    ]
    return {
        "ids": ids,
        "root": ids[0],
        "parent": int(model.body_parentid[ids[0]]),
        "mass_kg": mass,
        "com_club_frame_m": (root_rot.T @ (com - data.xpos[ids[0]])).tolist(),
        "inertia_about_com_kg_m2": (root_rot.T @ inertia @ root_rot).tolist(),
        "shaft_linear_density_kg_m": (
            float(sum(model.body_mass[b] for b in links[:-1]) / sum(spans))
            if spans
            else None
        ),
    }


def _verify_driver(club: dict[str, Any], metadata: dict[str, Any]) -> list[str]:
    """PR #16091 ``verify_driver``: the names of the checks that fail."""
    steel = GATE_X100_RAW_MASS_KG / GATE_X100_RAW_LENGTH_M
    inertia = np.asarray(club["inertia_about_com_kg_m2"], dtype=float)
    eig = np.linalg.eigvalsh((inertia + inertia.T) / 2.0)
    failures = []
    if abs(metadata["length_m"] - GATE_LENGTH_M) > GATE_LENGTH_TOL_M:
        failures.append("length_m")
    if abs(club["mass_kg"] - metadata["total_mass_kg"]) > GATE_METADATA_MASS_TOL_KG:
        failures.append("metadata_mass_kg")
    density = club["shaft_linear_density_kg_m"]
    if density is None or abs(density - steel) > steel * GATE_DENSITY_TOL:
        failures.append("shaft_steel_density")
    if not (
        eig.min() > 0.0
        and eig.max() <= eig.sum() - eig.max() + 1e-12
        and np.allclose(inertia, inertia.T, atol=1e-12)
    ):
        failures.append("inertia_physical")
    return failures


def _mass_matrix_and_bias(xml: str):
    """(qM, qfrc_bias) at three configurations — the rigid-inertia witness."""
    import mujoco

    model = _compile(xml)
    states = []
    for phase in (0.0, 0.03, -0.04):
        data = mujoco.MjData(model)
        data.qpos[:] = model.qpos0 + phase
        data.qvel[:] = phase
        mujoco.mj_forward(model, data)
        mass = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, mass, data.qM)
        states.append((mass, data.qfrc_bias.copy()))
    return states


@pytest.fixture(scope="module")
def driver_spec() -> dict[str, Any]:
    """The checked-in rigid-shaft full-body-v1 anthropometric spec."""
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def pinned_tiger() -> tuple[dict[str, Any], str]:
    """The hash-pinned Tiger 2000 spec and its archived model.xml."""
    with zipfile.ZipFile(ARCHIVE) as zf:
        return json.loads(zf.read(PINNED_SPEC)), zf.read(PINNED_XML).decode("utf-8")


# --- the defect, characterised on the current default export ------------------


def test_default_export_still_merges_hand_mass_into_the_club_body(
    driver_spec: dict[str, Any],
) -> None:
    """Guard the blast radius: partitioning is opt-in, the legacy bytes stay."""
    raw = json.dumps(driver_spec, indent=2).encode()
    legacy, _ = export_full_body_mjcf(raw)
    assert legacy == _export(driver_spec, club_hand_partition=False)
    merged = sum(
        float(s["mass_kg"])
        for s in _club_body(driver_spec)["solids"]
        if is_hand_solid(str(s["name"]))
    )
    assert merged == pytest.approx(MERGED_HAND_MASS_KG, abs=1e-12)
    club = _measure_club(legacy)
    assert club["mass_kg"] == pytest.approx(
        driver_spec["club"]["total_mass_kg"] + merged, abs=1e-9
    )


# --- the partition ------------------------------------------------------------


def test_partition_removes_hand_mass_from_the_compiled_club_subtree(
    driver_spec: dict[str, Any],
) -> None:
    club = _measure_club(_export(driver_spec, club_hand_partition=True))
    assert club["mass_kg"] == pytest.approx(
        driver_spec["club"]["total_mass_kg"], abs=1e-9
    )


def test_partition_reparents_the_club_onto_a_dedicated_hand_body(
    driver_spec: dict[str, Any],
) -> None:
    xml, meta = export_full_body_mjcf(
        json.dumps(driver_spec, indent=2).encode(), club_hand_partition=True
    )
    model = _compile(xml)
    club = _measure_club(xml)
    names = {int(b): model.body(int(b)).name for b in range(model.nbody)}
    assert names[club["parent"]] == HAND_PARTITION_BODY
    assert not [names[b] for b in club["ids"] if "Hand" in names[b]]
    assert meta["club_hand_partition"] == {
        "partitioned": True,
        "hand_body": HAND_PARTITION_BODY,
        "club_body": _club_body(driver_spec)["name"],
        "hand_mass_kg": MERGED_HAND_MASS_KG,
    }


def test_partition_preserves_total_mass_and_coordinates(
    driver_spec: dict[str, Any],
) -> None:
    plain, split = (
        _compile(_export(driver_spec)),
        _compile(_export(driver_spec, club_hand_partition=True)),
    )
    assert split.nbody == plain.nbody + 1
    assert (split.nq, split.nv) == (plain.nq, plain.nv)
    assert split.body_subtreemass[0] == pytest.approx(
        plain.body_subtreemass[0], abs=1e-12
    )


def test_partition_leaves_the_rigid_inertia_distribution_unchanged(
    driver_spec: dict[str, Any],
) -> None:
    """A jointless child is one rigid body, so qM and the bias forces cannot move.

    ``qacc`` is deliberately not compared: the dual-grip closure weld is
    compliant under stock ``mj_step`` (the export declares ``stock mj_step
    unqualified``) and re-resolves against the redistributed body, so it moves
    by ~1e-3 relative. The inertial claim is the mass matrix and bias.
    """
    plain = _mass_matrix_and_bias(_export(driver_spec))
    split = _mass_matrix_and_bias(_export(driver_spec, club_hand_partition=True))
    assert len(split) == len(plain)
    for merged, partitioned in zip(plain, split, strict=True):
        for before, after in zip(merged, partitioned, strict=True):
            np.testing.assert_allclose(after, before, rtol=0, atol=MASS_MATRIX_TOL)


def test_partition_applies_the_bare_club_inertial_from_the_shared_partition(
    driver_spec: dict[str, Any],
) -> None:
    """Compiled club mass/COM/inertia == club_inertia_partition's bare club.

    The composite hands-plus-club inertial is what the gate rejects, so the
    shared NSX-01 partition is the authority this exporter must agree with.
    """
    from src.shared.python.biomechanics.club_inertia_partition import (
        club_solids_partition,
    )

    joint = next(
        j
        for j in driver_spec["joints"]
        if j["child"] == _club_body(driver_spec)["name"]
    )
    follower = np.linalg.inv(np.asarray(joint["child_to_follower"], float))
    bare = club_solids_partition(driver_spec).bare_club.expressed_in(follower)
    club = _measure_club(_export(driver_spec, club_hand_partition=True))
    assert club["mass_kg"] == pytest.approx(bare.mass_kg, abs=1e-9)
    assert np.asarray(club["com_club_frame_m"], float) == pytest.approx(
        bare.com_m, abs=1e-9
    )
    merged = _measure_club(_export(driver_spec))["inertia_about_com_kg_m2"]
    assert not np.allclose(merged, club["inertia_about_com_kg_m2"], atol=1e-6)


def test_partition_is_a_no_op_when_the_club_body_has_no_welded_hands(
    driver_spec: dict[str, Any],
) -> None:
    plain = _compile(_export(driver_spec))
    spec = copy.deepcopy(driver_spec)
    club = _club_body(spec)
    club["solids"] = [s for s in club["solids"] if not is_hand_solid(str(s["name"]))]
    split, meta = export_full_body_mjcf(
        json.dumps(spec, indent=2).encode(), club_hand_partition=True
    )
    assert _compile(split).nbody == plain.nbody
    assert meta["club_hand_partition"] == {"partitioned": False}


@pytest.mark.parametrize(
    "mutate, expected",
    [
        (lambda s: s["club"].__setitem__("total_mass_kg", 0.9), "club mass"),
        (lambda s: s["club"].__setitem__("length_m", 0.0), "club length"),
        (lambda s: s["club"].__setitem__("length_m", True), "club length"),
        (lambda s: s.pop("club"), "club record"),
        (lambda s: s["closure"].__setitem__("body_b", "somewhere/else"), "closure"),
    ],
)
def test_partition_refuses_a_spec_that_contradicts_itself(
    driver_spec: dict[str, Any], mutate: Any, expected: str
) -> None:
    """Design by Contract: a wrong club record fails loudly, never silently."""
    spec = copy.deepcopy(driver_spec)
    mutate(spec)
    with pytest.raises(ValueError, match=expected):
        export_full_body_mjcf(
            json.dumps(spec, indent=2).encode(), club_hand_partition=True
        )


# --- the sourced Titleist 975D / Dynamic Gold X100 numbers --------------------


def test_975d_is_43_5_inches_on_an_x100_steel_shaft() -> None:
    club = club_models.TIGER_2000_975D_X100
    assert club.name == "driver"
    assert club.length_m == pytest.approx(43.5 * 0.0254, abs=1e-12)
    steel = GATE_X100_RAW_MASS_KG / GATE_X100_RAW_LENGTH_M
    span = club.length_m - club.grip_length_m
    assert club.shaft_mass_kg / span == pytest.approx(steel, rel=1e-12)
    assert club.total_mass_kg > club_models.DRIVER.total_mass_kg


def test_975d_does_not_assert_unpublished_numbers() -> None:
    """No primary source gives the 975D head mass or a 2000 swing weight."""
    provenance = club_models.TIGER_2000_975D_PROVENANCE
    assert provenance["head_mass_status"].startswith("unpublished")
    assert provenance["swing_weight_status"].startswith("unpublished")
    urls = [str(source["url"]) for source in provenance["sources"]]
    assert any("titleist" in url for url in urls)
    assert any("truetemper" in url for url in urls)
    assert any("golf.com" in url for url in urls)


def test_sourced_club_record_clears_the_length_and_mass_checks(
    driver_spec: dict[str, Any],
) -> None:
    """A re-clubbed document states 43.5 in and its compiled club weighs that club."""
    spec = apply_club(driver_spec, club_models.TIGER_2000_975D_X100)
    assert spec["club"]["length_m"] == pytest.approx(GATE_LENGTH_M, abs=1e-12)
    club = _measure_club(_export(spec, club_hand_partition=True))
    assert club["mass_kg"] == pytest.approx(
        spec["club"]["total_mass_kg"], abs=GATE_METADATA_MASS_TOL_KG
    )
    assert abs(spec["club"]["length_m"] - GATE_LENGTH_M) <= GATE_LENGTH_TOL_M
    inertia = np.asarray(club["inertia_about_com_kg_m2"], float)
    eig = np.linalg.eigvalsh(inertia)
    assert eig.min() > 0.0 and eig.max() <= eig.sum() - eig.max() + 1e-12


def test_compiled_975d_carries_sourced_mass_length_and_shaft_density(
    driver_spec: dict[str, Any],
) -> None:
    """The compiled Titleist 975D reports the issue's sourced club (#16097).

    Mass is the sourced head + Dynamic Gold X100 shaft + grip (the hand-merged
    1.347 kg club is the defect). Playing length is 43.5 in (1.1049 m): the
    compiled shaft span plus the grip. Shaft linear density is the published
    X100 raw weight over its 40.0 in raw length, about 0.128 kg/m.
    """
    sourced = club_models.TIGER_2000_975D_X100
    spec = apply_club(driver_spec, sourced)
    xml = _export(spec, club_hand_partition=True)
    compiled = _measure_club(xml)
    playing_length_m = _compiled_shaft_span_m(xml) + sourced.grip_length_m
    assert compiled["mass_kg"] == pytest.approx(
        sourced.total_mass_kg, abs=GATE_METADATA_MASS_TOL_KG
    )
    assert playing_length_m == pytest.approx(GATE_LENGTH_M, abs=GATE_LENGTH_TOL_M)
    assert compiled["shaft_linear_density_kg_m"] == pytest.approx(
        club_models.X100_LINEAR_DENSITY_KG_M, rel=GATE_DENSITY_TOL
    )
    assert _verify_driver(compiled, spec["club"]) == []


def test_steel_shaft_cannot_be_chained_yet_and_the_gate_needs_the_chain() -> None:
    """The flexible shaft still cannot be built as an X100 steel tube.

    :func:`build_shaft_chain` sizes its tube from a graphite density keyed on
    the club *name* (``club_shaft_chain.DENSITY_KG_M3``). X100 steel at 43.5 in
    needs a section area the tapered tip cannot hold, so the chain refuses it.
    The compiled rigid 975D carries the sourced linear density on jointless
    stations instead of inventing that steel bending stiffness.
    """
    club = club_models.TIGER_2000_975D_X100
    with pytest.raises(Exception, match="wall_thickness"):
        build_shaft_chain(club, 4, flex="Stiff", torsion=False)


# --- the pinned Tiger 2000 archive, which the re-pin must replace -------------


def test_pinned_tiger_model_fails_three_gate_checks(pinned_tiger: Any) -> None:
    """Characterises the archive #16097 asks to re-pin: it is not authentic.

    The partition alone repairs the mass check; length and steel density come
    from the club record, which the pinned archive was built with as the generic
    catalogue driver.

    Re-pinning is deferred, not faked. That ``model_xml_sha256`` is cited by
    ``src/config/tiger_2000_scorecard_gates.json``,
    ``src/config/tiger_2000_heldout_phase_annotations.json``,
    ``assets/player_models/SHA256SUMS`` and the frame-pin evidence note, and the
    archive's ``review_pose.json`` is hash-bound to it; ``main``'s exporter no
    longer reproduces those bytes exactly, so a regenerated archive would change
    the fitted-motion baseline as well as the club.
    """
    spec, pinned_xml = pinned_tiger
    club = _measure_club(pinned_xml)
    assert club["mass_kg"] == pytest.approx(1.346757979, abs=1e-6)
    assert _verify_driver(club, spec["club"]) == [
        "length_m",
        "metadata_mass_kg",
        "shaft_steel_density",
    ]


def test_partition_repairs_the_mass_check_on_the_pinned_model(
    pinned_tiger: Any,
) -> None:
    """Same spec, partitioned compile: only length and steel density are left."""
    spec, _ = pinned_tiger
    club = _measure_club(_export(spec, club_hand_partition=True))
    assert club["mass_kg"] == pytest.approx(
        spec["club"]["total_mass_kg"], abs=GATE_METADATA_MASS_TOL_KG
    )
    assert _verify_driver(club, spec["club"]) == ["length_m", "shaft_steel_density"]


def test_current_exporter_no_longer_reproduces_the_pinned_bytes(
    pinned_tiger: Any,
) -> None:
    """Records the drift that a re-pin must resolve deliberately, not silently."""
    spec, pinned_xml = pinned_tiger
    pin = json.loads(GATES.read_text(encoding="utf-8"))["pinned_reference"]
    exported = _export(spec).encode("utf-8")
    assert (
        hashlib.sha256(pinned_xml.encode("utf-8")).hexdigest()
        == pin["model_xml_sha256"]
    )
    assert hashlib.sha256(exported).hexdigest() != pin["model_xml_sha256"]
