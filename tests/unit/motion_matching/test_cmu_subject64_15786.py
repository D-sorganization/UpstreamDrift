"""CMU Subject 64 C3D -> BodyTarget mapping tests (#15786 WP-5).

Red-first TDD and design-by-contract tests for mapping the CMU Subject 64
Plug-in-Gait marker set (``64_01.c3d``..``64_15.c3d``; 44 labels per trial,
45 in ``64_01`` which also carries ``RHEE-1``) into canonical ``BodyTarget``
trajectories with explicit club-marker and trial-identity provenance.

Every contract check here must also hold under ``python -O``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from src.shared.python.motion_matching.body_target import BodyTarget
from src.shared.python.motion_matching.club_target import AlignOptions
from src.shared.python.motion_matching.loaders.c3d_body import (
    canonical_body_marker_names,
    read_c3d_marker_arrays,
)
from src.shared.python.motion_matching.loaders.cmu_subject64 import (
    CMU_SUBJECT64_CLUB_MARKERS,
    CMU_SUBJECT64_CONFIG_PATH,
    CMU_SUBJECT64_MARKER_MAP,
    CMU_SUBJECT64_MIN_VALID_FRAME_FRACTION,
    CMU_SUBJECT64_SAMPLE_RATE_HZ,
    CmuSubject64Config,
    CmuSubject64TrialMapping,
    classify_cmu_subject64_trial,
    load_cmu_subject64_body_target,
    load_cmu_subject64_config,
)
from tests.helpers.ezc3d_support import require_ezc3d

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
CMU_64_DIR = REPO_ROOT / "data" / "cmu_mocap" / "subject_64"
CMU_64_01 = CMU_64_DIR / "64_01.c3d"
CMU_64_11 = CMU_64_DIR / "64_11.c3d"
LANDMARKS = REPO_ROOT / "src" / "config" / "cov_landmark_correspondence.json"
READER = "src.shared.python.motion_matching.loaders.c3d_body._import_c3d_reader_class"


def _explicit_opts() -> AlignOptions:
    """Valid caller options: a one-sample window from the start of the trial."""
    return AlignOptions(
        sample_rate_hz=CMU_SUBJECT64_SAMPLE_RATE_HZ,
        simulation_time_s=1.0 / CMU_SUBJECT64_SAMPLE_RATE_HZ,
        time_alignment="address",
    )


def _valid_frame_fraction(target: BodyTarget) -> float:
    return float(np.isfinite(target.marker_xyz).all(axis=(1, 2)).mean())


def test_cmu_trial_files_are_versioned() -> None:
    """The trials are committed, so the real-data tests never skip on absence."""
    cfg = load_cmu_subject64_config()
    missing = [t for t in cfg.trials if not (CMU_64_DIR / f"{t}.c3d").is_file()]
    if missing:
        pytest.fail(f"CMU Subject 64 trials missing from {CMU_64_DIR}: {missing}")


# ---------------------------------------------------------------------------
# Marker map: canonical targets, documented basis, symmetry
# ---------------------------------------------------------------------------


def test_marker_map_targets_are_canonical_unique_and_include_wrists() -> None:
    targets = list(CMU_SUBJECT64_MARKER_MAP.values())
    assert len(set(targets)) == len(targets)
    assert set(targets) <= set(canonical_body_marker_names())
    assert {"RWristTop", "LWristTop"} <= set(targets)
    for src_name in CMU_SUBJECT64_MARKER_MAP:
        assert src_name.startswith("Subject1:")
        assert src_name not in CMU_SUBJECT64_CLUB_MARKERS


def test_marker_map_is_left_right_symmetric() -> None:
    """Every L-side entry has the mirrored R-side entry and vice versa."""
    prefix = "Subject1:"
    for src_name, target in CMU_SUBJECT64_MARKER_MAP.items():
        label = src_name.removeprefix(prefix)
        if label[0] not in "LR" or target[0] not in "LR":
            continue
        other = {"L": "R", "R": "L"}[label[0]]
        mirror_src = f"{prefix}{other}{label[1:]}"
        expected = f"{other}{target[1:]}"
        assert CMU_SUBJECT64_MARKER_MAP.get(mirror_src) == expected, src_name


_RECOVERED = {
    "Subject1:CLAV": "Clavicle",
    "Subject1:STRN": "Sternum",
    "Subject1:T10": "BackT10",
    "Subject1:RBAC": "BackRight",
    **{
        f"Subject1:{side}{label}": f"{side}{target}"
        for side in "LR"
        for label, target in (
            ("WRA", "WristRadial"),
            ("FIN", "Hand"),
            ("FRM", "Forearm"),
            ("FHD", "HeadFront"),
            ("BHD", "HeadBack"),
            ("THI", "Thigh"),
            ("SHN", "Shank"),
            ("HEE", "Heel"),
        )
    },
}
_DUPLICATE = "Subject1:RHEE-1"


def test_recovered_anatomy_keeps_distinct_landmarks() -> None:
    cfg = load_cmu_subject64_config()
    assert _RECOVERED.items() <= cfg.marker_map.items()
    assert cfg.marker_aliases == {_DUPLICATE: "Subject1:RHEE"}
    assert len(cfg.marker_map) == 41
    assert not cfg.unmapped_reasons
    assert CMU_SUBJECT64_MARKER_MAP["Subject1:LSHO"] == "LShoulderTop"
    assert CMU_SUBJECT64_MARKER_MAP["Subject1:RSHO"] == "RShoulderTop"


def _cited_landmark_claim(target: str, basis: str) -> bool:
    """True when ``basis`` makes a claim about ``target`` the landmark file backs.

    Two claim forms are accepted, each checked against the parsed structure
    rather than the copied text: ``target`` is a source marker of a derived
    joint centre whose full derivation is quoted, or ``target`` is the marker
    itself in ``excluded_mappings`` whose full rationale is quoted.
    """
    landmarks = json.loads(LANDMARKS.read_text(encoding="utf-8"))
    quoted = basis.split('"')[1]
    source_of = [
        j["joint_name"]
        for j in landmarks["derived_joint_centres"]
        if j["derivation"] == quoted and target in j["source_markers"]
    ]
    if any(
        f"{target} is a source marker of the {n} joint centre" in basis
        for n in source_of
    ):
        return True
    itself = [
        x
        for x in landmarks["excluded_mappings"]
        if x["marker_or_keypoint"] == target and x["rationale"] == quoted
    ]
    return bool(itself) and f"{target} is the marker itself" in basis


def test_every_mapped_target_is_backed_by_the_landmark_structure() -> None:
    """No entry claims a one-to-one definition the landmark file does not make."""
    cfg = load_cmu_subject64_config()
    assert set(cfg.marker_basis) == set(cfg.marker_map)
    for src_name, target in cfg.marker_map.items():
        basis = cfg.marker_basis[src_name]
        assert " defines " not in basis, src_name
        if src_name in _RECOVERED and target != "BackRight":
            assert src_name in basis and target in basis
            continue
        assert _cited_landmark_claim(target, basis), (src_name, basis)


def test_a_waist_marker_is_not_claimed_to_be_the_pelvis_definition() -> None:
    """The pelvis derivation consumes WaistLeft; it does not define LFWT 1:1."""
    quote = '"Midpoint of front waist markers and back waist markers"'
    one_to_one = f"WaistLeft: cov_landmark_correspondence.json defines {quote}"
    assert not _cited_landmark_claim("WaistLeft", one_to_one)
    wrong_joint = f"WaistLeft is a source marker of the neck joint centre ({quote})"
    assert not _cited_landmark_claim("WaistLeft", wrong_joint)


@pytest.mark.parametrize("trial", [f"64_{i:02d}" for i in range(1, 16)])
def test_every_trial_label_is_mapped_club_or_documented(trial: str) -> None:
    """No label in any trial is dropped without a recorded reason."""
    require_ezc3d()
    cfg = load_cmu_subject64_config()
    metadata, _, _ = read_c3d_marker_arrays(CMU_64_DIR / f"{trial}.c3d", ())
    labels = set(metadata.marker_labels)
    result = load_cmu_subject64_body_target(CMU_64_DIR / f"{trial}.c3d")
    assert set(result.mapped_markers) == labels - set(cfg.club_markers)
    assert not result.unmapped_markers
    assert np.isfinite(result.body_target.marker_xyz).all()
    assert result.body_target.marker_names[:21] == (
        "WaistLeft",
        "WaistRight",
        "WaistLBack",
        "WaistRBack",
        "BackTop",
        "LShoulderTop",
        "LUArmHigh",
        "LElbowOut",
        "LWristTop",
        "LKneeOut",
        "LAnkleOut",
        "LToeIn",
        "LToeOut",
        "RShoulderTop",
        "RUArmHigh",
        "RElbowOut",
        "RWristTop",
        "RKneeOut",
        "RAnkleOut",
        "RToeIn",
        "RToeOut",
    )


def test_64_01_has_45_marker_labels() -> None:
    require_ezc3d()
    mapping = load_cmu_subject64_body_target(CMU_64_01)
    n_total = (
        len(mapping.mapped_markers)
        + len(mapping.club_markers_present)
        + len(mapping.unmapped_markers)
    )
    assert n_total == 45
    assert _DUPLICATE in mapping.mapped_markers
    assert set(mapping.unmapped_reasons) == set(mapping.unmapped_markers)
    assert all(mapping.unmapped_reasons.values())


# ---------------------------------------------------------------------------
# Orientation
# ---------------------------------------------------------------------------


def test_real_64_01_is_z_up_with_shoulders_above_feet() -> None:
    """The CMU capture is already Z-up; the output golfer must stand up."""
    require_ezc3d()
    target = load_cmu_subject64_body_target(CMU_64_01).body_target
    names = list(target.marker_names)
    xyz = target.marker_xyz

    def mean_pos(name: str) -> np.ndarray:
        series = xyz[:, names.index(name), :]
        return series[np.isfinite(series).all(axis=1)].mean(axis=0)

    upper = (mean_pos("LShoulderTop") + mean_pos("RShoulderTop")) / 2
    lower = (mean_pos("LToeIn") + mean_pos("RToeIn")) / 2
    offset = upper - lower
    assert int(np.argmax(np.abs(offset))) == 2
    assert offset[2] > 0
    # Height dominates: the horizontal offset is smaller than the vertical one.
    assert np.hypot(offset[0], offset[1]) < offset[2]


# ---------------------------------------------------------------------------
# Real trials and trial identity
# ---------------------------------------------------------------------------


def test_load_cmu_subject64_swing_produces_validated_body_target() -> None:
    require_ezc3d()
    mapping = load_cmu_subject64_body_target(CMU_64_01)
    assert isinstance(mapping, CmuSubject64TrialMapping)
    assert mapping.trial_id == "64_01"
    assert mapping.trial_kind == "golf_swing"
    assert mapping.trial_kind_basis.startswith("pinned_sha256:")
    assert mapping.club_marker_status == "wep_markers_present"
    assert mapping.club_markers_present == CMU_SUBJECT64_CLUB_MARKERS
    assert isinstance(mapping.body_target, BodyTarget)
    assert mapping.body_target.marker_names == tuple(CMU_SUBJECT64_MARKER_MAP.values())
    assert mapping.body_target.marker_xyz.shape[1] == len(CMU_SUBJECT64_MARKER_MAP)


def test_load_cmu_subject64_putt_classifies_putt_trial() -> None:
    require_ezc3d()
    mapping = load_cmu_subject64_body_target(CMU_64_11)
    assert mapping.trial_id == "64_11"
    assert mapping.trial_kind == "putt"
    assert isinstance(mapping.body_target, BodyTarget)


@pytest.mark.parametrize("trial", [CMU_64_01, CMU_64_11], ids=["swing", "putt"])
def test_default_load_covers_the_whole_trial(trial: Path) -> None:
    """The default window keeps the backswing: no grid frame past the data."""
    require_ezc3d()
    _, raw_time, _ = read_c3d_marker_arrays(trial, ())
    target = load_cmu_subject64_body_target(trial).body_target
    step = 1.0 / CMU_SUBJECT64_SAMPLE_RATE_HZ
    assert target.time[-1] >= raw_time[-1] - raw_time[0] - step
    assert _valid_frame_fraction(target) >= CMU_SUBJECT64_MIN_VALID_FRAME_FRACTION
    assert 0 < target.impact_idx < target.time.size - 1


def test_a_window_past_the_data_fails_closed() -> None:
    """An impact-aligned window that drops the backswing is rejected, not padded."""
    require_ezc3d()
    _, raw_time, _ = read_c3d_marker_arrays(CMU_64_01, ())
    past_the_data = AlignOptions(
        sample_rate_hz=CMU_SUBJECT64_SAMPLE_RATE_HZ,
        simulation_time_s=float(raw_time[-1] - raw_time[0]),
        time_alignment="impact",
    )
    with pytest.raises(ValueError, match="valid-frame fraction"):
        load_cmu_subject64_body_target(CMU_64_01, past_the_data)


def test_renamed_trial_fails_digest_check(tmp_path: Path) -> None:
    """A putt copied under a swing name must not be classed as a swing."""
    renamed = tmp_path / "64_01.c3d"
    renamed.write_bytes(CMU_64_11.read_bytes())
    with pytest.raises(ValueError, match="digest"):
        load_cmu_subject64_body_target(renamed)


def test_explicit_trial_id_overrides_file_name(tmp_path: Path) -> None:
    require_ezc3d()
    renamed = tmp_path / "copy_of_putt.c3d"
    renamed.write_bytes(CMU_64_11.read_bytes())
    mapping = load_cmu_subject64_body_target(renamed, trial_id="64_11")
    assert (mapping.trial_id, mapping.trial_kind) == ("64_11", "putt")


def test_classify_cmu_subject64_trial_distinguishes_swings_and_putts() -> None:
    cfg = load_cmu_subject64_config()
    for trial_id, (kind, _) in cfg.trials.items():
        assert classify_cmu_subject64_trial(trial_id) == kind
    kinds = [classify_cmu_subject64_trial(t) for t in sorted(cfg.trials)]
    assert kinds.count("golf_swing") == 10
    assert kinds.count("putt") == 5


@pytest.mark.parametrize(
    "bad",
    ["64_99", "64_00", "64_1", "64_20", "Subject64_64_01", "64_01 ", "64_\u0660\u0661"],
)
def test_classify_rejects_unknown_trial_ids(bad: str) -> None:
    with pytest.raises(ValueError, match="trial_id"):
        classify_cmu_subject64_trial(bad)


@pytest.mark.parametrize("bad", [None, 6401, b"64_01"])
def test_classify_rejects_non_str_trial_ids(bad: object) -> None:
    with pytest.raises(TypeError, match="trial_id"):
        classify_cmu_subject64_trial(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ["64_1.c3d", "64_20.c3d", "Subject64_64_01.c3d"])
def test_loader_rejects_unknown_trial_file_names(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_bytes(b"not-a-trial")
    with pytest.raises(ValueError, match="trial_id"):
        load_cmu_subject64_body_target(path)


# ---------------------------------------------------------------------------
# Fake-reader tests (no ezc3d needed)
# ---------------------------------------------------------------------------

# Illustrative standing heights of the fake capture, keyed by label suffix.
_HEIGHT_M = {"C7": 1.45, "SHO": 1.40, "ANK": 0.08, "TOE": 0.03, "MT5": 0.03}
_FAKE_FRAMES = 24
_FAKE_BYTES = b"fake-c3d"


def _fake_points(y_up: bool) -> tuple[pd.DataFrame, SimpleNamespace]:
    times = np.arange(_FAKE_FRAMES, dtype=np.float64) / CMU_SUBJECT64_SAMPLE_RATE_HZ
    rows: list[dict[str, object]] = []
    for marker_idx, src_name in enumerate(CMU_SUBJECT64_MARKER_MAP):
        label = src_name.removeprefix("Subject1:")
        height = next((h for k, h in _HEIGHT_M.items() if label.endswith(k)), 0.9)
        for frame_idx, t in enumerate(times):
            dx = (
                0.02 * np.sin(np.pi * frame_idx / (_FAKE_FRAMES - 1))
                if "WRB" in src_name
                else 0.0
            )
            h0, h1 = 0.1 * (marker_idx % 5) + dx, 0.05 * (marker_idx // 5)
            # A Y-up source stores height in y; a Z-up source stores it in z.
            x, y, z = (h0, height, -h1) if y_up else (h0, h1, height)
            rows.append(
                {"frame": frame_idx, "time": t, "marker": src_name}
                | {"x": x, "y": y, "z": z}
            )
    meta = SimpleNamespace(
        frame_count=_FAKE_FRAMES,
        frame_rate=CMU_SUBJECT64_SAMPLE_RATE_HZ,
        marker_labels=list(CMU_SUBJECT64_MARKER_MAP.keys()),
        events=[],
    )
    return pd.DataFrame(rows), meta


def _install_fake(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    y_up: bool = False,
    points: tuple[pd.DataFrame, SimpleNamespace] | None = None,
) -> tuple[Path, CmuSubject64Config]:
    df, meta = points or _fake_points(y_up)

    class _FakeReader:
        def __init__(self, _path: Path) -> None:
            pass

        def get_metadata(self) -> SimpleNamespace:
            return meta

        def points_dataframe(self, **_kwargs: object) -> pd.DataFrame:
            return df

    monkeypatch.setattr(READER, lambda: _FakeReader)
    fake_c3d = tmp_path / "64_05.c3d"
    fake_c3d.write_bytes(_FAKE_BYTES)
    cfg = load_cmu_subject64_config()
    trials = dict(cfg.trials)
    trials["64_05"] = ("golf_swing", hashlib.sha256(_FAKE_BYTES).hexdigest())
    return fake_c3d, replace(cfg, trials=MappingProxyType(trials))


def _short_opts() -> AlignOptions:
    return AlignOptions(
        sample_rate_hz=CMU_SUBJECT64_SAMPLE_RATE_HZ,
        simulation_time_s=(_FAKE_FRAMES - 6) / CMU_SUBJECT64_SAMPLE_RATE_HZ,
        time_alignment="none",
    )


def test_load_records_absent_club_markers_transparently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_c3d, cfg = _install_fake(monkeypatch, tmp_path)
    mapping = load_cmu_subject64_body_target(fake_c3d, _short_opts(), config=cfg)
    assert mapping.trial_id == "64_05"
    assert mapping.trial_kind == "golf_swing"
    assert mapping.club_markers_present == ()
    assert mapping.club_marker_status == "absent"


def test_declared_y_up_source_is_rotated_to_z_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_c3d, cfg = _install_fake(monkeypatch, tmp_path, y_up=True)
    mapping = load_cmu_subject64_body_target(
        fake_c3d, _short_opts(), config=replace(cfg, source_up_axis="+y")
    )
    names = list(mapping.body_target.marker_names)
    z = mapping.body_target.marker_xyz[..., 2]
    top = np.nanmean(z[:, names.index("BackTop")])
    assert top > np.nanmean(z[:, names.index("LAnkleOut")])


def test_wrong_declared_up_axis_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Y-up source declared as Z-up would lie down: reject it."""
    fake_c3d, cfg = _install_fake(monkeypatch, tmp_path, y_up=True)
    with pytest.raises(ValueError, match="up axis"):
        load_cmu_subject64_body_target(fake_c3d, _short_opts(), config=cfg)


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("source_up_axis", "-x", "source_up_axis"),
        ("sample_rate_hz", True, "sample_rate_hz"),
        ("min_valid_frame_fraction", 1.5, "min_valid_frame_fraction"),
        ("min_valid_frame_fraction", True, "min_valid_frame_fraction"),
        ("default_time_alignment", "impact", "default_time_alignment"),
        ("club_markers", "Subject1:WEP1", "club_markers"),
        ("club_markers", [1, 2], "club_markers"),
        ("marker_map", [], "marker_map"),
        ("marker_aliases", True, "marker_aliases"),
        ("marker_aliases", [], "marker_aliases"),
        ("marker_aliases", {"Subject1:RHEE-1": "Subject1:LHEE"}, "RHEE-1"),
    ],
)
def test_bad_settings_are_rejected(
    tmp_path: Path, key: str, value: object, match: str
) -> None:
    raw = _raw_config()
    raw[key] = value
    with pytest.raises((ValueError, TypeError), match=match):
        load_cmu_subject64_config(_write_config(tmp_path, raw))


def _write_config(tmp_path: Path, raw: object) -> Path:
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def _raw_config() -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(
        CMU_SUBJECT64_CONFIG_PATH.read_text(encoding="utf-8")
    )
    return raw


@pytest.mark.parametrize(
    "key",
    [
        "club_markers",
        "source_up_axis",
        "sample_rate_hz",
        "default_time_alignment",
        "min_valid_frame_fraction",
        "orientation_upper_targets",
        "marker_map",
        "marker_aliases",
        "unmapped_reasons",
        "trials",
    ],
)
def test_missing_top_level_setting_names_file_and_field(
    tmp_path: Path, key: str
) -> None:
    raw = _raw_config()
    del raw[key]
    with pytest.raises(ValueError, match=f"cfg.json.*missing.*{key}"):
        load_cmu_subject64_config(_write_config(tmp_path, raw))


@pytest.mark.parametrize("field", ["target", "basis"])
def test_missing_marker_map_entry_field_names_it(tmp_path: Path, field: str) -> None:
    raw = _raw_config()
    del raw["marker_map"]["Subject1:LFWT"][field]
    with pytest.raises(ValueError, match=f"cfg.json.*Subject1:LFWT.*missing.*{field}"):
        load_cmu_subject64_config(_write_config(tmp_path, raw))


@pytest.mark.parametrize(("field", "value"), [("sha256", 7), ("kind", None)])
def test_mistyped_trial_field_names_it(
    tmp_path: Path, field: str, value: object
) -> None:
    raw = _raw_config()
    raw["trials"]["64_01"][field] = value
    with pytest.raises(TypeError, match=f"cfg.json.*64_01.*{field}"):
        load_cmu_subject64_config(_write_config(tmp_path, raw))


def test_missing_trial_field_names_it(tmp_path: Path) -> None:
    raw = _raw_config()
    del raw["trials"]["64_01"]["sha256"]
    with pytest.raises(ValueError, match="cfg.json.*64_01.*missing.*sha256"):
        load_cmu_subject64_config(_write_config(tmp_path, raw))


def test_non_object_config_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="cfg.json"):
        load_cmu_subject64_config(_write_config(tmp_path, []))


def test_config_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="cfg.json"):
        load_cmu_subject64_config(tmp_path / "cfg.json")


def test_config_directory_path_raises_file_not_found(tmp_path: Path) -> None:
    (tmp_path / "cfg.json").mkdir()
    with pytest.raises(FileNotFoundError, match="cfg.json"):
        load_cmu_subject64_config(tmp_path / "cfg.json")


def test_config_non_path_raises_type_error() -> None:
    with pytest.raises(TypeError, match="path"):
        load_cmu_subject64_config(cast(Any, 42))


# ---------------------------------------------------------------------------
# Contract checks (must hold under python -O)
# ---------------------------------------------------------------------------


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_cmu_subject64_body_target(tmp_path / "64_01.c3d")


def test_non_path_raises_type_error() -> None:
    with pytest.raises(TypeError, match="path"):
        load_cmu_subject64_body_target(42)  # type: ignore[arg-type]


@pytest.mark.parametrize("config", [{}, "x"])
def test_config_must_be_a_cmu_subject64_config(config: object) -> None:
    with pytest.raises(TypeError, match="CmuSubject64Config"):
        classify_cmu_subject64_trial("64_01", config=cast(Any, config))
    with pytest.raises(TypeError, match="CmuSubject64Config"):
        load_cmu_subject64_body_target(CMU_64_01, config=cast(Any, config))


@pytest.mark.parametrize("opts", ["fast", {"sample_rate_hz": 120.0}])
def test_opts_must_be_align_options(opts: object) -> None:
    with pytest.raises(TypeError, match="AlignOptions"):
        load_cmu_subject64_body_target(CMU_64_01, opts)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("sample_rate_hz", float("inf"), ValueError),
        ("sample_rate_hz", float("nan"), ValueError),
        ("sample_rate_hz", 0.0, ValueError),
        ("sample_rate_hz", True, TypeError),
        ("sample_rate_hz", "120", TypeError),
        ("simulation_time_s", float("inf"), ValueError),
        ("simulation_time_s", -1.0, ValueError),
        ("simulation_time_s", True, TypeError),
    ],
)
def test_opts_values_must_be_finite_positive_numbers(
    field: str, value: object, error: type[Exception]
) -> None:
    overrides: dict[str, Any] = {field: value}
    opts = replace(_explicit_opts(), **overrides)
    with pytest.raises(error, match=field):
        load_cmu_subject64_body_target(CMU_64_01, opts)


@pytest.mark.parametrize(
    ("value", "error", "match"),
    [
        (5, TypeError, r"cfg.json.*unmapped_reasons\[Subject1:T10\]"),
        ("", ValueError, r"cfg.json.*unmapped_reasons\[Subject1:T10\].*non-empty"),
        ("   ", ValueError, r"cfg.json.*unmapped_reasons\[Subject1:T10\].*non-empty"),
        (None, TypeError, r"cfg.json.*unmapped_reasons\[Subject1:T10\]"),
    ],
)
def test_unmapped_reason_values_must_be_non_empty_strings(
    tmp_path: Path, value: object, error: type[Exception], match: str
) -> None:
    raw = _raw_config()
    raw["unmapped_reasons"]["Subject1:T10"] = value
    with pytest.raises(error, match=match):
        load_cmu_subject64_config(_write_config(tmp_path, raw))


@pytest.mark.parametrize(
    ("value", "error"),
    [("", ValueError), ("   ", ValueError), (None, TypeError)],
)
def test_basis_values_must_be_non_empty_strings(
    tmp_path: Path, value: object, error: type[Exception]
) -> None:
    raw = _raw_config()
    raw["marker_map"]["Subject1:LFWT"]["basis"] = value
    with pytest.raises(error, match=r"cfg.json.*Subject1:LFWT.*basis"):
        load_cmu_subject64_config(_write_config(tmp_path, raw))


def test_huge_int_config_value_names_the_field(tmp_path: Path) -> None:
    raw = _raw_config()
    raw["sample_rate_hz"] = 10**400
    with pytest.raises(ValueError, match="sample_rate_hz"):
        load_cmu_subject64_config(_write_config(tmp_path, raw))


def test_empty_trials_table_is_rejected(tmp_path: Path) -> None:
    raw = _raw_config()
    raw["trials"] = {}
    with pytest.raises(ValueError, match=r"cfg.json.*trials.*non-empty"):
        load_cmu_subject64_config(_write_config(tmp_path, raw))


def test_malformed_json_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "cfg.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match=r"cfg.json.*not valid JSON"):
        load_cmu_subject64_config(path)


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (-0.1, ValueError),
        (True, TypeError),
        ("0.25", TypeError),
    ],
)
def test_opts_impact_target_must_be_a_finite_non_negative_number(
    value: object, error: type[Exception]
) -> None:
    opts = replace(_explicit_opts(), impact_target_t_s=value)  # type: ignore[arg-type]
    with pytest.raises(error, match="impact_target_t_s"):
        load_cmu_subject64_body_target(CMU_64_01, opts)


def test_opts_impact_target_must_fit_the_window() -> None:
    opts = replace(
        _explicit_opts(),
        time_alignment="impact",
        simulation_time_s=0.5,
        impact_target_t_s=0.75,
    )
    with pytest.raises(ValueError, match="impact_target_t_s"):
        load_cmu_subject64_body_target(CMU_64_01, opts)


@pytest.mark.parametrize("field", ["sample_rate_hz", "impact_target_t_s"])
def test_huge_int_opts_value_names_the_field(field: str) -> None:
    opts = replace(_explicit_opts(), **cast(Any, {field: 10**400}))
    with pytest.raises(ValueError, match=field):
        load_cmu_subject64_body_target(CMU_64_01, opts)


@pytest.mark.parametrize(
    ("marker_map", "match"),
    [
        ({}, "non-empty"),
        ({"Subject1:LFWT": "WaistLeft", "Subject1:RFWT": "WaistLeft"}, "duplicate"),
        ({"Subject1:LFWT": "NotACanonicalName"}, "canonical"),
        ({"Subject1:WEP1": "RWristTop"}, "club marker"),
        ({"": "WaistLeft"}, "non-empty"),
    ],
)
def test_marker_map_is_validated_at_entry(
    marker_map: dict[str, str], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        load_cmu_subject64_body_target(CMU_64_01, marker_map=marker_map)


def test_marker_map_must_be_a_mapping() -> None:
    with pytest.raises(TypeError, match="marker_map"):
        load_cmu_subject64_body_target(
            CMU_64_01,
            marker_map=[("Subject1:LFWT", "WaistLeft")],  # type: ignore[arg-type]
        )


def test_synthetic_heel_alias_fills_only_missing_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    df, meta = _fake_points(False)
    heel = df.marker == "Subject1:RHEE"
    duplicate = df.loc[heel].assign(marker=_DUPLICATE, x=1.2)
    df.loc[heel & (df.frame == 0), "x"] = np.nan
    meta.marker_labels.append(_DUPLICATE)
    path, cfg = _install_fake(
        monkeypatch, tmp_path, points=(pd.concat([df, duplicate]), meta)
    )
    result = load_cmu_subject64_body_target(path, _short_opts(), config=cfg)
    assert set(_RECOVERED) | {_DUPLICATE} <= set(result.mapped_markers)
    target = result.body_target
    for source, name in _RECOVERED.items():
        expected = df.loc[df.marker == source, ["x", "y", "z"]].to_numpy(copy=True)
        if name == "RHeel":
            expected[0, 0] = 1.2
        np.testing.assert_allclose(
            target.marker_xyz[:, target.marker_names.index(name)],
            expected[: len(target.time)],
            atol=1e-12,
        )


@pytest.mark.parametrize("source", [*_RECOVERED, _DUPLICATE])
def test_cannot_demote_recovered_marker(tmp_path: Path, source: str) -> None:
    raw = _raw_config()
    group = "marker_aliases" if source == _DUPLICATE else "marker_map"
    raw.get(group, {}).pop(source, None)
    raw["unmapped_reasons"][source] = "dropped"
    with pytest.raises(ValueError, match=source):
        load_cmu_subject64_config(_write_config(tmp_path, raw))


@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan])
def test_invalid_recovered_stream_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: float
) -> None:
    df, meta = _fake_points(False)
    df.loc[df.marker == "Subject1:LFIN", "x"] = value
    path, cfg = _install_fake(monkeypatch, tmp_path, points=(df, meta))
    with pytest.raises(ValueError, match="LFIN"):
        load_cmu_subject64_body_target(path, config=cfg)


@pytest.mark.parametrize("label", ["Subject1:UNKNOWN", "Subject1:LFIN"])
def test_unexpected_or_missing_label_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, label: str
) -> None:
    df, meta = _fake_points(False)
    if label in meta.marker_labels:
        meta.marker_labels.remove(label)
    else:
        meta.marker_labels.append(label)
    path, cfg = _install_fake(monkeypatch, tmp_path, points=(df, meta))
    with pytest.raises(ValueError, match=label):
        load_cmu_subject64_body_target(path, config=cfg)


def test_partial_nan_heel_alias_does_not_mix_axes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    df, meta = _fake_points(False)
    heel = df.marker == "Subject1:RHEE"
    duplicate = df.loc[heel].assign(marker=_DUPLICATE, x=1.2)
    df.loc[heel & (df.frame == 1), "x"] = np.nan
    duplicate.loc[duplicate.frame == 1, "y"] = np.nan
    meta.marker_labels.append(_DUPLICATE)
    path, cfg = _install_fake(
        monkeypatch, tmp_path, points=(pd.concat([df, duplicate]), meta)
    )
    result = load_cmu_subject64_body_target(path, _short_opts(), config=cfg)
    heel_xyz = result.body_target.marker_xyz[
        :, result.body_target.marker_names.index("RHeel")
    ]
    # Frame 1 must come from gap-filling primary RHEE, not from partial-NaN alternate x=1.2.
    assert not np.isclose(heel_xyz[1, 0], 1.2, rtol=1e-6, atol=1e-9)


def test_heel_alias_cannot_be_mapped_or_club_marker(tmp_path: Path) -> None:
    raw = _raw_config()
    raw["club_markers"].append(_DUPLICATE)
    with pytest.raises(ValueError, match=_DUPLICATE):
        load_cmu_subject64_config(_write_config(tmp_path, raw))
    bad_map = dict(CMU_SUBJECT64_MARKER_MAP) | {_DUPLICATE: "HeadFront"}
    with pytest.raises(ValueError, match=_DUPLICATE):
        load_cmu_subject64_body_target(CMU_64_01, marker_map=bad_map)
