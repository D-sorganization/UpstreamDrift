"""Failing-first contract tests for perturbation intervention manifest (#16159 slice 4)."""

from __future__ import annotations

import inspect
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from src.shared.python.perturbation.intervention_manifest import (
    MANIFEST_SCHEMA_ID,
    IMPACT_STATE_ALLOWED_KEYS,
    SETTINGS_PATH,
    TORQUE_RESIDUAL_TOL_MAX_NM,
    TORQUE_RESIDUAL_TOL_NM,
    ManifestSettingsError,
    load_manifest_settings,
    InterventionManifest,
    InterventionManifestError,
    InterventionSpec,
    build_intervention_manifest,
    canonical_manifest_json,
    verify_intervention_manifest,
)

pytestmark = pytest.mark.unit


def _valid_kwargs(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "manifest_id": "manifest-16159-001",
        "anchor_id": "anchor-14917-a1",
        "anchor_commit": "a" * 40,
        "model_hash": "b" * 64,
        "evidence_level": "open_loop_replay",
        "training_eligible": True,
        "kp": 0.0,
        "kd": 0.0,
        "state_reset_count": 0,
        "torque_residual_nm": 5e-13,
        "impact_state": {"clubhead_speed_mps": 42.5, "face_angle_rad": -0.0},
        "notes": "cold open-loop baseline",
    }
    base.update(overrides)
    return base


def _build(**fields: object) -> InterventionManifest:
    return build_intervention_manifest(InterventionSpec(**fields))  # type: ignore[arg-type]


def test_build_and_verify_sealed_frozen_manifest() -> None:
    manifest = _build(**_valid_kwargs())  # type: ignore[arg-type]
    assert isinstance(manifest, InterventionManifest)
    assert manifest.schema == MANIFEST_SCHEMA_ID
    assert verify_intervention_manifest(manifest) is True
    with pytest.raises(AttributeError):
        manifest.kp = 1.0  # type: ignore[misc]


def test_canonical_json_sorts_keys_forbids_nan_and_normalizes_neg_zero() -> None:
    m_neg = _build(
        **_valid_kwargs(impact_state={"path_angle_rad": -0.0, "face_angle_rad": 1.5})  # type: ignore[arg-type]
    )
    m_pos = _build(
        **_valid_kwargs(impact_state={"face_angle_rad": 1.5, "path_angle_rad": 0.0})  # type: ignore[arg-type]
    )
    raw = canonical_manifest_json(m_neg)
    assert "-0.0" not in raw
    assert raw == canonical_manifest_json(m_pos)
    assert m_neg.seal_sha256 == m_pos.seal_sha256
    parsed = json.loads(raw)
    assert list(parsed.keys()) == sorted(parsed.keys())


def test_verify_rejects_mutated_field_with_constant_time_compare(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _build(**_valid_kwargs())  # type: ignore[arg-type]
    calls: list[tuple[str, str]] = []
    import hmac

    real_compare = hmac.compare_digest

    def spy_compare(a: str, b: str) -> bool:
        calls.append((a, b))
        return real_compare(a, b)

    monkeypatch.setattr(hmac, "compare_digest", spy_compare)
    assert verify_intervention_manifest(manifest) is True
    assert len(calls) == 1

    mutated = replace(manifest, notes="tampered")
    with pytest.raises(InterventionManifestError, match="seal"):
        verify_intervention_manifest(mutated)


def test_torque_residual_must_stay_within_tolerance() -> None:
    ok = _build(
        **_valid_kwargs(torque_residual_nm=TORQUE_RESIDUAL_TOL_NM)  # type: ignore[arg-type]
    )
    assert verify_intervention_manifest(ok) is True
    with pytest.raises(InterventionManifestError, match="torque_residual_nm"):
        _build(**_valid_kwargs(torque_residual_nm=1.1e-12))  # type: ignore[arg-type]
    with pytest.raises(InterventionManifestError, match="torque_residual_nm"):
        _build(**_valid_kwargs(torque_residual_nm=-1e-13))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad",
    [{"kp": 1.0}, {"kd": 0.1}, {"state_reset_count": 1}, {"state_reset_count": -1}],
)
def test_cold_open_loop_requires_zero_gains_and_resets(bad: dict[str, object]) -> None:
    with pytest.raises(InterventionManifestError):
        _build(**_valid_kwargs(**bad))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_key",
    ["carry", "carry_m", "spin", "spin_rpm", "launch", "launch_angle", "dispersion"],
)
def test_impact_state_rejects_post_impact_keys(bad_key: str) -> None:
    with pytest.raises(InterventionManifestError, match="post-impact"):
        _build(
            **_valid_kwargs(impact_state={"clubhead_speed_mps": 40.0, bad_key: 1.0})  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("level", ["synthetic", "native_sim"])
def test_training_eligible_forbidden_for_synthetic_or_native_sim(level: str) -> None:
    with pytest.raises(InterventionManifestError, match="training_eligible"):
        _build(
            **_valid_kwargs(evidence_level=level, training_eligible=True)  # type: ignore[arg-type]
        )
    ok = _build(
        **_valid_kwargs(evidence_level=level, training_eligible=False)  # type: ignore[arg-type]
    )
    assert ok.training_eligible is False


@pytest.mark.parametrize("bad_val", [True, False, math.nan, math.inf, -math.inf, "1.0"])
def test_rejects_bool_nan_inf_before_float_conversion(bad_val: object) -> None:
    with pytest.raises(InterventionManifestError):
        _build(**_valid_kwargs(torque_residual_nm=bad_val))  # type: ignore[arg-type]
    with pytest.raises(InterventionManifestError):
        _build(
            **_valid_kwargs(impact_state={"clubhead_speed_mps": bad_val})  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "bad_path",
    [
        "C:\\Users\\dieter\\run.json",
        "/home/antigravity/secret.txt",
        "/Users/alice/data.csv",
        "~/local/file.txt",
        "file:///tmp/x.json",
    ],
)
def test_rejects_machine_local_paths_in_text_fields(bad_path: str) -> None:
    with pytest.raises(InterventionManifestError, match="machine-local"):
        _build(**_valid_kwargs(notes=bad_path))  # type: ignore[arg-type]
    with pytest.raises(InterventionManifestError, match="machine-local"):
        _build(**_valid_kwargs(manifest_id=bad_path))  # type: ignore[arg-type]


def test_builder_stays_within_the_architecture_parameter_budget() -> None:
    """CI's check_architecture_budget caps functions at 8 parameters (#16159 slice 4)."""
    assert len(inspect.signature(build_intervention_manifest).parameters) <= 8


def test_spec_is_a_frozen_value_object() -> None:
    spec = InterventionSpec(**_valid_kwargs())  # type: ignore[arg-type]
    with pytest.raises(AttributeError):
        spec.kp = 1.0  # type: ignore[misc]
    assert (
        build_intervention_manifest(spec).seal_sha256
        == _build(**_valid_kwargs()).seal_sha256
    )


@pytest.mark.parametrize(
    "good_key",
    ["spine_tilt_rad", "prelaunch_wrist_angle_rad"],
)
def test_impact_state_accepts_pre_impact_keys_with_substring_overlap(
    good_key: str,
) -> None:
    manifest = _build(
        **_valid_kwargs(impact_state={"clubhead_speed_mps": 40.0, good_key: 0.3})  # type: ignore[arg-type]
    )
    assert verify_intervention_manifest(manifest) is True


def test_verify_rejects_duplicate_or_unsorted_impact_state() -> None:
    manifest = _build(
        **_valid_kwargs(impact_state={"clubhead_speed_mps": 1.0, "face_angle_rad": 0.2})  # type: ignore[arg-type]
    )
    dup = replace(
        manifest,
        impact_state=(
            ("clubhead_speed_mps", 1.0),
            ("clubhead_speed_mps", 40.0),
            ("face_angle_rad", 0.2),
        ),
    )
    with pytest.raises(InterventionManifestError):
        verify_intervention_manifest(dup)
    unsorted = replace(
        manifest, impact_state=(("face_angle_rad", 0.2), ("clubhead_speed_mps", 1.0))
    )
    with pytest.raises(InterventionManifestError):
        verify_intervention_manifest(unsorted)


def test_contract_errors_wrap_non_ascii_seal_mapping_state_and_overflow() -> None:
    manifest = _build(**_valid_kwargs())  # type: ignore[arg-type]
    with pytest.raises(InterventionManifestError):
        verify_intervention_manifest(replace(manifest, seal_sha256="é" * 64))
    with pytest.raises(InterventionManifestError):
        verify_intervention_manifest(
            replace(
                manifest,
                impact_state={"clubhead_speed_mps": 1.0},  # type: ignore[arg-type]
            )
        )
    with pytest.raises(InterventionManifestError):
        _build(**_valid_kwargs(torque_residual_nm=10**400))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "extra_path",
    [
        "/root/run.json",
        "/opt/data/x",
        "/mnt/c/x",
        "/private/var/x",
        "/Volumes/disk/x",
        "C:/Users/me/x",
    ],
)
def test_rejects_additional_machine_local_roots(extra_path: str) -> None:
    with pytest.raises(InterventionManifestError, match="machine-local"):
        _build(**_valid_kwargs(notes=extra_path))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "embedded_path",
    [
        "out=/home/me/x",
        "path:/root/x",
        "see=C:\\Users\\x",
        "log,/tmp/x",
        "[/opt/x]",
    ],
)
def test_rejects_machine_local_paths_after_punctuation(embedded_path: str) -> None:
    with pytest.raises(InterventionManifestError, match="machine-local"):
        _build(**_valid_kwargs(notes=embedded_path))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "relative", ["relative/home/x", "docs/tmp/notes", "v1.0/opt/x"]
)
def test_relative_paths_that_contain_a_root_name_are_not_machine_local(
    relative: str,
) -> None:
    manifest = _build(**_valid_kwargs(notes=relative))  # type: ignore[arg-type]
    assert verify_intervention_manifest(manifest) is True


@pytest.mark.parametrize(
    "env_path",
    [
        "%APPDATA%\\x",
        "%LOCALAPPDATA%\\x",
        "%HOMEPATH%\\x",
        "$env:USERPROFILE\\x",
        "/1000/x",
        "$TMPDIR/x",
        "$XDG_DATA_HOME/x",
        "$PWD/out",
        "${USERPROFILE}\\x",
    ],
)
def test_rejects_env_var_and_numeric_root_paths(env_path: str) -> None:
    with pytest.raises(InterventionManifestError, match="machine-local"):
        _build(**_valid_kwargs(notes=env_path))  # type: ignore[arg-type]


@pytest.mark.parametrize("unit_note", ["torque 3 N*m /s", "units m /s^2"])
def test_unit_notation_is_not_a_machine_local_path(unit_note: str) -> None:
    manifest = _build(**_valid_kwargs(notes=unit_note))  # type: ignore[arg-type]
    assert verify_intervention_manifest(manifest) is True


@pytest.mark.parametrize(
    "camel_key", ["spinRate", "ballSpin", "carryM", "launchAngleDeg"]
)
def test_impact_state_rejects_camel_case_post_impact_keys(camel_key: str) -> None:
    with pytest.raises(InterventionManifestError, match="post-impact"):
        _build(
            **_valid_kwargs(impact_state={"clubhead_speed_mps": 40.0, camel_key: 1.0})  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("good_key", ["spineTiltRad", "spine_tilt_rad"])
def test_camel_case_split_keeps_pre_impact_keys(good_key: str) -> None:
    manifest = _build(
        **_valid_kwargs(impact_state={"clubhead_speed_mps": 40.0, good_key: 0.3})  # type: ignore[arg-type]
    )
    assert verify_intervention_manifest(manifest) is True


def test_verify_wraps_a_non_str_impact_state_key() -> None:
    manifest = _build(**_valid_kwargs())  # type: ignore[arg-type]
    for bad_key in ([1], 5, None):
        tampered = replace(manifest, impact_state=((bad_key, 1.0),))  # type: ignore[arg-type]
        with pytest.raises(InterventionManifestError, match="impact_state"):
            verify_intervention_manifest(tampered)


FLIGHT_KEYS = [
    "backspin_rpm", "sidespin_rpm", "spinrate", "SPINRATE", "carrydistance_m",
    "launchangle_deg", "ball_speed_mps", "BallSpeed", "smash_factor", "apex_m",
    "total_distance_m", "offline_m", "descent_angle_deg", "hang_time_s",
]  # fmt: skip


@pytest.mark.parametrize("bad_key", FLIGHT_KEYS)
def test_impact_state_rejects_every_name_off_the_allowlist(bad_key: str) -> None:
    with pytest.raises(InterventionManifestError, match="allowlist"):
        _build(**_valid_kwargs(impact_state={"clubhead_speed_mps": 40.0, bad_key: 1.0}))  # type: ignore[arg-type]


def test_impact_state_accepts_the_allowlisted_epic_quantities() -> None:
    state = dict.fromkeys(sorted(IMPACT_STATE_ALLOWED_KEYS), 0.5)
    assert (
        verify_intervention_manifest(_build(**_valid_kwargs(impact_state=state)))
        is True
    )  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "path",
    [
        "/srv/runs/x.json", "/data/x", "/workspace/x", "/etc/x", "/usr/local/x",
        "/media/usb/x", "/run/user/1000/x", "$HOME/x", "%USERPROFILE%\\x", "~alice/x",
    ],
)  # fmt: skip
def test_rejects_any_absolute_or_home_relative_path(path: str) -> None:
    with pytest.raises(InterventionManifestError, match="machine-local"):
        _build(**_valid_kwargs(notes=path))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "text", ["kp/kd ratio", "https://x.org/home/y", "relative/home/x"]
)
def test_benign_slashes_are_not_machine_local(text: str) -> None:
    assert verify_intervention_manifest(_build(**_valid_kwargs(notes=text))) is True  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "key", [" clubhead_speed_mps", "clubhead_speed_mps ", "\tface_angle_rad"]
)
def test_impact_state_rejects_keys_with_surrounding_whitespace(key: str) -> None:
    with pytest.raises(InterventionManifestError, match="whitespace"):
        _build(**_valid_kwargs(impact_state={key: 1.0}))  # type: ignore[arg-type]


def test_camel_and_snake_duplicates_collide() -> None:
    with pytest.raises(InterventionManifestError, match="collide"):
        _build(
            **_valid_kwargs(impact_state={"faceAngleRad": 1.0, "face_angle_rad": 2.0})
        )  # type: ignore[arg-type]


def test_settings_come_from_the_config_file(tmp_path: Path) -> None:
    raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    assert load_manifest_settings() == (
        raw["torque_residual_tol_nm"]["value"],
        frozenset(raw["impact_state_allowed_keys"]["keys"]),
    )
    assert raw["torque_residual_tol_nm"]["value"] == TORQUE_RESIDUAL_TOL_NM
    assert (
        raw["torque_residual_tol_nm"]["basis"]
        and raw["impact_state_allowed_keys"]["basis"]
    )
    custom = tmp_path / "s.json"
    custom.write_text(
        json.dumps(
            {
                "torque_residual_tol_nm": {"value": 5e-13, "basis": "t"},
                "impact_state_allowed_keys": {"keys": ["only_key"], "basis": "t"},
            }
        ),
        encoding="utf-8",
    )
    assert load_manifest_settings(str(custom)) == (5e-13, frozenset({"only_key"}))


@pytest.mark.parametrize("tol", [0, -1.0, True, math.nan, math.inf, "1e-12"])
def test_settings_loader_rejects_bad_tolerance(tol: object, tmp_path: Path) -> None:
    bad = tmp_path / "s.json"
    bad.write_text(
        json.dumps(
            {
                "torque_residual_tol_nm": {"value": tol},
                "impact_state_allowed_keys": {"keys": ["k"]},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_manifest_settings(bad)


@pytest.mark.parametrize("empty_path", ["", "   "])
def test_settings_loader_rejects_empty_path(empty_path: str) -> None:
    with pytest.raises(ValueError):
        load_manifest_settings(empty_path)
    assert load_manifest_settings(None) == load_manifest_settings()


def test_settings_loader_maps_missing_and_malformed_files_to_domain_error(
    tmp_path: Path,
) -> None:
    with pytest.raises(ManifestSettingsError):
        load_manifest_settings(tmp_path / "missing.json")
    bad = tmp_path / "s.json"
    bad.write_text("not json", encoding="utf-8")
    with pytest.raises(ManifestSettingsError):
        load_manifest_settings(bad)
    bad.write_text(json.dumps([1, 2]), encoding="utf-8")
    with pytest.raises(ManifestSettingsError):
        load_manifest_settings(bad)
    bad.write_text(
        json.dumps({"torque_residual_tol_nm": {"value": 1e-12}}), encoding="utf-8"
    )
    with pytest.raises(ManifestSettingsError):
        load_manifest_settings(bad)


@pytest.mark.parametrize("bad_key", ["clubheadSpeed", "CARRY_M", " clubhead_speed_mps"])
def test_settings_loader_rejects_non_canonical_allowlist_keys(
    bad_key: str, tmp_path: Path
) -> None:
    bad = tmp_path / "s.json"
    bad.write_text(
        json.dumps(
            {
                "torque_residual_tol_nm": {"value": 1e-12},
                "impact_state_allowed_keys": {"keys": [bad_key]},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ManifestSettingsError):
        load_manifest_settings(bad)


def test_settings_loader_rejects_tolerance_above_the_gate_ceiling(
    tmp_path: Path,
) -> None:
    bad = tmp_path / "s.json"
    bad.write_text(
        json.dumps(
            {
                "torque_residual_tol_nm": {"value": 1e6},
                "impact_state_allowed_keys": {"keys": ["k"]},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ManifestSettingsError):
        load_manifest_settings(bad)


def test_shipped_settings_stay_canonical_and_within_the_gate_ceiling() -> None:
    assert 0.0 < TORQUE_RESIDUAL_TOL_NM <= TORQUE_RESIDUAL_TOL_MAX_NM
    assert all(k == k.strip() and k == k.lower() for k in IMPACT_STATE_ALLOWED_KEYS)
