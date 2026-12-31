"""Hardening regressions for the C3D privacy metadata schema (#16989)."""

from __future__ import annotations

import ast
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.body_segment_parameters.de_leva_1996 import table4_row
from src.shared.python.motion_matching import c3d_privacy_metadata_schema as mod

pytestmark = pytest.mark.unit

PRIVACY_TEST_MODULES: tuple[str, ...] = (
    "test_c3d_privacy_metadata_schema_15786.py",
    "test_c3d_privacy_hardening_16989.py",
)

DE_LEVA_ROWS: dict[str, str] = {
    "head": "head_vert_midg",
    "trunk_upper": "upt_supr_xyph",
    "trunk_lower": "mpt_xyph_omph",
    "pelvis": "lpt_omph_midh",
    "upper_arm": "upper_arm_sjc_ejc",
    "forearm": "forearm_ejc_wjc",
    "hand": "hand_wjc_met3",
    "thigh": "thigh_hjc_kjc",
    "shank": "shank_kjc_lmal",
    "foot": "foot_heel_ttip",
}


def _sanitize(**overrides: object) -> mod.SanitizedC3DMetadataV1:
    fields: dict[str, Any] = {
        "raw_subject_token": "Synthetic Golfer Alpha",
        "capture_cohort": "cmu_subject_64",
        "baseline_id": "capture-A",
        "trial_id": "64_07",
        "height_m": 1.82,
        "mass_kg": 82.5,
        "frame_rate_hz": 120.0,
        "marker_labels": ("LASI", "RASI"),
        "required_markers": ("LASI",),
        "anon_salt": "synthetic_unit_test_salt_0123456789",
    }
    fields.update(overrides)
    return mod.sanitize_and_normalize_c3d_metadata(**fields)


def test_segment_fractions_match_the_canonical_de_leva_table() -> None:
    raw_total = 0.0
    for name, actual in zip(
        mod.SEGMENT_NAMES_16, mod.SEGMENT_MASS_FRACTIONS_16, strict=True
    ):
        segment = name.removeprefix("left_").removeprefix("right_")
        expected = table4_row(DE_LEVA_ROWS[segment], "male").mass_fraction
        raw_total += expected
        if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-9):
            raise AssertionError(f"{name}: {actual} != de Leva {expected}")
    if not math.isclose(raw_total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise AssertionError(f"de Leva partition sums to {raw_total}, not 1")


@pytest.mark.parametrize("mass_kg", (35.0, 82.5, 180.0))
def test_normalized_segment_masses_are_proportional_and_mirror_symmetric(
    mass_kg: float,
) -> None:
    """#16989 item 1 residual: never pad the last slot.

    The named partition is proportional (``fraction * mass`` for every
    slot), so mirrored segments carry bit-identical masses and the
    fractions -- not a residual dumped on ``right_foot`` -- decide every
    slot. A factory that assigned the arithmetic residual to the last
    slot breaks the exact left/right equality even when the error is
    only float dust.
    """
    anthro = mod.normalize_anthropometry(1.82, mass_kg, "capture-A")
    index = {name: i for i, name in enumerate(mod.SEGMENT_NAMES_16)}
    for name, position in index.items():
        if not name.startswith("left_"):
            continue
        mirror = "right_" + name.removeprefix("left_")
        left = anthro.segment_masses_kg[position]
        right = anthro.segment_masses_kg[index[mirror]]
        if left != right:
            raise AssertionError(
                f"{name}/{mirror} masses differ: {left!r} != {right!r}"
            )
    for name, fraction, actual in zip(
        mod.SEGMENT_NAMES_16,
        mod.SEGMENT_MASS_FRACTIONS_16,
        anthro.segment_masses_kg,
        strict=True,
    ):
        expected = fraction * mass_kg
        if actual != expected:
            raise AssertionError(
                f"{name}: {actual!r} is not its declared share {expected!r}"
            )
    if not math.isclose(
        math.fsum(anthro.segment_masses_kg), mass_kg, rel_tol=1e-12, abs_tol=0.0
    ):
        raise AssertionError("proportional segment masses do not sum to mass_kg")


def test_segment_partition_provenance_never_assigns_a_residual() -> None:
    """#16989 item 1 residual: the provenance must not claim last-slot padding."""
    provenance = mod.SEGMENT_PARTITION_PROVENANCE[mod.SEGMENT_PARTITION_ID]
    text = " ".join((provenance.method, *provenance.caveats)).lower()
    if "residual" in text or "last slot" in text:
        raise AssertionError(f"provenance still assigns a residual: {text!r}")


@pytest.mark.parametrize("bump", (1e-6, 5e-10, -9e-10))
def test_partition_verifier_rejects_a_forged_last_slot_bump(bump: float) -> None:
    """Forged masses: a compensated last-slot bump or short must refuse.

    The change (kg), including ones below the total's 1e-9 rounding budget, is
    compensated on the first slot so the total still closes; only exact
    recomputation of every declared share catches it.
    """
    anthro = mod.normalize_anthropometry(1.82, 82.5, "capture-A")
    forged = list(anthro.segment_masses_kg)
    forged[-1] += bump
    forged[0] -= bump
    with pytest.raises(mod.C3DMetadataContractError, match="segment_masses_kg"):
        mod.NormalizedAnthropometryV1(
            baseline_id=anthro.baseline_id,
            height_m=anthro.height_m,
            mass_kg=anthro.mass_kg,
            stature_scale=anthro.stature_scale,
            mass_scale=anthro.mass_scale,
            segment_masses_kg=tuple(forged),
            segment_partition_id=anthro.segment_partition_id,
        )


def test_tour_baselines_declare_that_their_values_are_unsourced() -> None:
    for baseline in mod.TOUR_AVERAGE_BASELINES.values():
        if "no measured or published source" not in baseline.provenance:
            raise AssertionError(f"{baseline.baseline_id} hides its provenance")


@pytest.mark.parametrize("key", ("SUBJECTS:NAMES", "notes", "vendor_extension"))
def test_cycle_under_any_header_key_is_rejected(key: str) -> None:
    cyclic: list[object] = []
    cyclic.append(cyclic)
    with pytest.raises(mod.C3DMetadataContractError, match="cyclic"):
        _sanitize(raw_c3d_headers={key: cyclic})


def test_unknown_header_content_never_changes_the_record() -> None:
    noisy = _sanitize(raw_c3d_headers={"vendor_extension": ["Synthetic Golfer"]})
    if noisy != _sanitize():
        raise AssertionError("raw headers must be validated, never retained")


def test_marker_labels_differing_only_by_case_are_duplicates() -> None:
    with pytest.raises(mod.MarkerSchemaError, match="duplicate"):
        _sanitize(marker_labels=("LASI", "lasi"))


def test_fullwidth_marker_label_is_rejected() -> None:
    with pytest.raises(mod.MarkerSchemaError):
        _sanitize(marker_labels=("LASI", "\uff2c\uff21\uff33\uff29"))


def test_newline_bearing_type_name_degrades_to_object() -> None:
    carrier = type("Sentinelbrook\n", (), {})
    kind = mod._redact(carrier()).kind
    if kind != "object":
        raise AssertionError(f"caller-chosen type name was echoed: {kind!r}")


@pytest.mark.parametrize("field", ("subject_hash", "trial_tag"))
def test_receipt_identifiers_reject_a_trailing_newline(field: str) -> None:
    fields: dict[str, Any] = {
        "subject_hash": "anon_" + "a" * 64,
        "capture_cohort": "private_optical",
        "baseline_id": "capture-A",
        "trial_tag": "trial_12345678",
        "height_m": 1.8,
        "mass_kg": 80.0,
        "frame_rate_hz": 120.0,
        "marker_labels": ("LASI",),
        "stature_scale": 1.0,
        "mass_scale": 1.0,
    }
    mod.SanitizedC3DMetadataV1(**fields)
    fields[field] += "\n"
    with pytest.raises(mod.C3DMetadataContractError, match=field):
        mod.SanitizedC3DMetadataV1(**fields)


def test_unresolvable_repo_root_fails_closed(tmp_path: Path) -> None:
    captures = tmp_path / "captures"
    captures.mkdir()
    with pytest.raises(mod.CaptureDataDirError, match="repo_root"):
        mod.resolve_private_capture_dir(
            env={"CAPTURE_DATA_DIR": str(captures)}, repo_root=tmp_path / "absent"
        )


def test_private_optical_end_to_end(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    captures = tmp_path / "captures"
    repo_root.mkdir()
    captures.mkdir()
    request: dict[str, Any] = {
        "capture_cohort": "private_optical",
        "trial_id": "Synthetic Golfer Alpha driver 1",
        "repo_root": repo_root,
    }
    record = _sanitize(**request, env={"CAPTURE_DATA_DIR": str(captures)})
    text = record.to_canonical_json()
    if not json.loads(text)["trial_tag"].startswith("trial_"):
        raise AssertionError("private trial id was not made opaque")
    if "Synthetic" in text or str(tmp_path) in text:
        raise AssertionError("private record leaked its subject or path")
    in_repo_link = tmp_path / "link"
    in_repo_link.symlink_to(repo_root, target_is_directory=True)
    for refused in (f"file://{captures}", str(in_repo_link)):
        with pytest.raises(mod.CaptureDataDirError):
            _sanitize(**request, env={"CAPTURE_DATA_DIR": refused})


def test_export_detects_a_record_tampered_after_sealing() -> None:
    record = _sanitize()
    object.__setattr__(record, "height_m", 1.9)
    with pytest.raises(mod.C3DMetadataContractError, match="digest mismatch"):
        record.to_canonical_json()


@pytest.mark.parametrize(
    "field,value",
    (
        ("metadata_sha256", b"0" * 64),
        ("metadata_sha256", 123),
        ("metadata_sha256", None),
        ("height_m", float("nan")),
        ("height_m", float("inf")),
        ("height_m", object()),
        ("marker_labels", (["LASI"],)),
    ),
)
def test_export_fails_closed_on_forged_wrong_typed_fields(
    field: str, value: object
) -> None:
    """Forged records recompute the seal; wrong types stay contract errors."""
    record = _sanitize()
    object.__setattr__(record, field, value)
    with pytest.raises(mod.C3DMetadataContractError):
        record.to_canonical_json()


@pytest.mark.parametrize(
    "field,value",
    (
        ("height_m", "1.80"),
        ("height_m", True),
        ("height_m", None),
        ("height_m", 99.0),
        ("frame_id", None),
        ("subject_hash", "John Smith"),
        ("trial_tag", "John Smith"),
        ("marker_labels", (["LASI"],)),
    ),
)
def test_export_revalidates_a_resealed_forged_record(field: str, value: object) -> None:
    """The seal is unkeyed, so export must not trust a recomputed digest."""
    record = _sanitize()
    object.__setattr__(record, field, value)
    object.__setattr__(record, "metadata_sha256", record._compute_digest())
    with pytest.raises(mod.C3DMetadataContractError):
        record.to_canonical_json()


@pytest.mark.parametrize("claim", ("\u00e9" * 64, "0" * 63, "A" * 64))
def test_malformed_digest_claim_is_a_contract_error(claim: str) -> None:
    record = _sanitize()
    object.__setattr__(record, "metadata_sha256", claim)
    with pytest.raises(mod.C3DMetadataContractError):
        record.to_canonical_json()
    with pytest.raises(mod.C3DMetadataContractError):
        replace(record)


@pytest.mark.parametrize(
    "field,value",
    (
        ("trial_id", 123),
        ("trial_id", True),
        ("trial_id", b"64_07"),
        ("trial_id", ["64_07"]),
        ("trial_id", float("nan")),
        ("trial_id", float("inf")),
        ("trial_tag", 123),
        ("trial_tag", False),
        ("trial_tag", b"trial_12345678"),
        ("trial_tag", ["trial_12345678"]),
        ("trial_tag", object()),
    ),
)
def test_non_string_trial_identifiers_are_type_errors(
    field: str, value: object
) -> None:
    """#16989 item 6 residual: the CMU cohort rejects wrong trial types by
    membership, but the tour/private cohorts silently ``str()``-coerced them
    (``123``, ``True``, ``b"64_07"``, NaN all minted opaque tags). The
    conflict check also compared ``str()`` forms, so ``123`` vs ``"123"``
    counted as agreeing. Both identifiers are strings or ``None``."""
    overrides: dict[str, object] = {
        "capture_cohort": "tour_baseline_capture_a_driver",
        "trial_id": "swing-1",
    }
    overrides[field] = value
    with pytest.raises(mod.C3DMetadataTypeError, match=field):
        _sanitize(**overrides)


def test_trial_conflict_is_not_masked_by_str_coercion() -> None:
    with pytest.raises(mod.C3DMetadataTypeError, match="trial_id"):
        _sanitize(
            capture_cohort="tour_baseline_capture_a_driver",
            trial_id=123,
            trial_tag="123",
        )


def test_agreeing_string_trial_identifiers_still_agree_after_stripping() -> None:
    record = _sanitize(
        capture_cohort="tour_baseline_capture_a_driver",
        trial_id=" swing-1 ",
        trial_tag="swing-1",
    )
    if not record.trial_tag.startswith("trial_"):
        raise AssertionError(f"tour trial was not made opaque: {record.trial_tag!r}")


@pytest.mark.parametrize("label", ["swing.rw3", "SWING.RW3", "swing.c3d"])
def test_marker_label_naming_a_raw_capture_file_is_refused(label: str) -> None:
    """An RW3 file name is a source-path leak exactly like a C3D one (#17412)."""
    with pytest.raises(mod.MarkerSchemaError, match="forbidden PII/path token"):
        mod._clean_marker(label)


@pytest.mark.parametrize("slot", (0, 15))
@pytest.mark.parametrize("delta", (5e-10, -9e-10))
def test_partition_verifier_checks_each_end_slot_alone(slot: int, delta: float) -> None:
    """Each end slot (0 and 15) must be checked individually against exact mass."""
    base = mod.normalize_anthropometry(1.82, 82.5, "capture-A")
    forged = list(base.segment_masses_kg)
    forged[slot] += delta
    with pytest.raises(mod.C3DMetadataContractError, match=rf"\[{slot}\]"):
        replace(base, segment_masses_kg=tuple(forged))


@pytest.mark.parametrize("count", (0, 1, 15, 17))
def test_named_partition_rejects_a_wrong_slot_count(count: int) -> None:
    """A 16-segment named partition must reject wrong slot counts at both ends."""
    base = mod.normalize_anthropometry(1.82, 82.5, "capture-A")
    segments = (*base.segment_masses_kg, 1e-12)[:count]
    with pytest.raises(mod.C3DMetadataContractError, match="declares 16 segments"):
        replace(base, segment_masses_kg=segments)


def test_privacy_test_modules_carry_no_bare_asserts() -> None:
    """#16989 item 9 residual: bare asserts vanish under ``python -O``.

    The schema keeps every source-module guard as an explicit ``if ...: raise``
    and the module itself is audited by
    ``test_module_contains_zero_bare_asserts_or_prints``; the same ``-O``
    invariant must hold for the tests that certify it, otherwise a green
    optimized run can hide a vacated check. The verdict is recomputed from the
    AST of both privacy test modules (including this file), so a bare assert
    reintroduced anywhere in the pair reddens this test at its exact line.
    """
    here = Path(__file__).resolve().parent
    violations: list[str] = []
    for module_name in PRIVACY_TEST_MODULES:
        source = (here / module_name).read_text(encoding="utf-8")
        tree = ast.parse(source)
        violations.extend(
            f"{module_name}:{node.lineno}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Assert)
        )
    if violations:
        raise AssertionError(
            "bare asserts prove nothing under python -O; use explicit raises: "
            + ", ".join(violations)
        )
