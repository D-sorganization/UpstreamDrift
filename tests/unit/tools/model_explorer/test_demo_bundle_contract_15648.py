"""The Model Explorer demo bundle must move onto the current golfer model.

Refs #15648 (plan item 4): the committed demo swing the explorer offers is
audited against ``src/config/golfer_model_legacy_assets.json`` and the
golfer model registry, and a legacy fallback is only used with a
``DeprecationWarning``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from src.tools.model_explorer import default_match, demo_bundle_contract
from src.tools.model_explorer.demo_bundle_contract import (
    MIN_NONZERO_EFFORT_ABS,
    audit_demo_bundle,
    load_legacy_bundle_set,
    resolve_bundle_with_legacy_fallback,
)

pytestmark = pytest.mark.unit
REPO_ROOT = Path(__file__).resolve().parents[4]
LEGACY_ASSETS = REPO_ROOT / "src" / "config" / "golfer_model_legacy_assets.json"
LEGACY_REL = "trunk_visuals/driver_v2_bundle.npz"


def _subject(**overrides: str) -> dict[str, str]:
    subject = {
        "hand_visual_backend": "skinned_human",
        "body_visual_backend": "skinned_cc0",
    }
    subject.update(overrides)
    return subject


def _write_raw_bundle(path: Path, efforts: np.ndarray, spec: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        spec=np.frombuffer(json.dumps(spec).encode("utf-8"), dtype=np.uint8),
        efforts=efforts,
    )
    return path


def _write_bundle(
    path: Path, efforts: np.ndarray, subject: dict[str, str] | None = None
) -> Path:
    spec = {"subject": _subject() if subject is None else subject, "joints": []}
    return _write_raw_bundle(path, np.asarray(efforts, dtype=np.float64), spec)


def _legacy_cfg(root: Path, entries: list[str]) -> Path:
    cfg = root / "legacy_assets.json"
    cfg.write_text(json.dumps({"legacy_bundles": entries}), encoding="utf-8")
    return cfg


def test_audit_accepts_skinned_bundle_with_nonzero_efforts(tmp_path: Path) -> None:
    efforts = np.array([[0.0, 12.5, -4.25], [1.5, 0.0, 8.75]])
    bundle = _write_bundle(tmp_path / "skinned" / "driver.npz", efforts)

    audit = audit_demo_bundle(bundle, tmp_path, _legacy_cfg(tmp_path, [LEGACY_REL]))

    assert audit.bundle_rel_path == "skinned/driver.npz"
    assert audit.hand_visual_backend == "skinned_human"
    assert audit.body_visual_backend == "skinned_cc0"
    assert audit.max_abs_effort == pytest.approx(12.5, abs=1e-12)


def test_audit_rejects_bundle_listed_as_legacy(tmp_path: Path) -> None:
    bundle = _write_bundle(tmp_path / LEGACY_REL, np.array([3.0, -2.0]))

    with pytest.raises(ValueError, match="legacy_bundles"):
        audit_demo_bundle(bundle, tmp_path, _legacy_cfg(tmp_path, [LEGACY_REL]))


def test_audit_rejects_bundle_outside_repo_root(tmp_path: Path) -> None:
    bundle = _write_bundle(tmp_path / "outside.npz", np.array([1.0]))
    root = tmp_path / "repo"
    root.mkdir()

    with pytest.raises(ValueError, match="repo_root"):
        audit_demo_bundle(bundle, root, _legacy_cfg(tmp_path, []))


@pytest.mark.parametrize(
    "bad_efforts",
    [
        np.zeros((4, 3)),
        np.full((4, 3), MIN_NONZERO_EFFORT_ABS * 0.5),
        np.array([1.0, np.nan, 2.0]),
        np.array([1.0, np.inf, 2.0]),
        np.zeros((0, 3)),
    ],
)
def test_audit_rejects_zero_subthreshold_or_nonfinite_efforts(
    tmp_path: Path, bad_efforts: np.ndarray
) -> None:
    bundle = _write_bundle(tmp_path / "skinned" / "bad.npz", bad_efforts)

    with pytest.raises(ValueError, match="efforts"):
        audit_demo_bundle(bundle, tmp_path, _legacy_cfg(tmp_path, []))


def test_audit_rejects_bool_efforts_instead_of_coercing_them(
    tmp_path: Path,
) -> None:
    bundle = _write_raw_bundle(
        tmp_path / "skinned" / "bool.npz",
        np.array([True, False, True]),
        {"subject": _subject()},
    )

    with pytest.raises(ValueError, match="efforts"):
        audit_demo_bundle(bundle, tmp_path, _legacy_cfg(tmp_path, []))


@pytest.mark.parametrize("bad_min", [True, "0.5", None])
def test_audit_rejects_non_numeric_min_effort_abs(
    tmp_path: Path, bad_min: object
) -> None:
    bundle = _write_bundle(tmp_path / "skinned" / "driver.npz", np.array([2.0]))

    with pytest.raises(ValueError, match="min_effort_abs"):
        audit_demo_bundle(
            bundle,
            tmp_path,
            _legacy_cfg(tmp_path, []),
            min_effort_abs=cast(float, bad_min),
        )


@pytest.mark.parametrize(
    "subject",
    [
        _subject(hand_visual_backend="capsule"),
        _subject(body_visual_backend="loft"),
        {},  # missing selectors resolve to the deprecated defaults
    ],
)
def test_audit_rejects_deprecated_golfer_parts(
    tmp_path: Path, subject: dict[str, str]
) -> None:
    bundle = _write_bundle(tmp_path / "skinned" / "old.npz", np.array([5.0]), subject)

    with pytest.raises(ValueError, match="deprecated"):
        audit_demo_bundle(bundle, tmp_path, _legacy_cfg(tmp_path, []))


@pytest.mark.parametrize(
    "subject",
    [
        {"hand_visual_backend": 7, "body_visual_backend": "skinned_cc0"},
        {"hand_visual_backend": "skinned_human", "body_visual_backend": 7},
        {
            "hand_visual_backend": ["skinned_human"],
            "body_visual_backend": "skinned_cc0",
        },
    ],
)
def test_audit_rejects_non_string_subject_selectors(
    tmp_path: Path, subject: dict[str, object]
) -> None:
    bundle = _write_raw_bundle(
        tmp_path / "skinned" / "bad.npz", np.array([5.0]), {"subject": subject}
    )

    with pytest.raises(ValueError, match="subject"):
        audit_demo_bundle(bundle, tmp_path, _legacy_cfg(tmp_path, []))


def test_audit_rejects_missing_subject_even_when_nothing_is_deprecated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The subject extraction is guarded on its own, not by the registry defaults."""
    monkeypatch.setattr(demo_bundle_contract, "deprecated_parts", lambda spec: ())
    bundle = _write_raw_bundle(tmp_path / "skinned" / "bad.npz", np.array([5.0]), {})

    with pytest.raises(ValueError, match="subject"):
        audit_demo_bundle(bundle, tmp_path, _legacy_cfg(tmp_path, []))


def test_fallback_treats_malformed_primary_subject_as_contract_failure(
    tmp_path: Path,
) -> None:
    fallback = _write_bundle(tmp_path / LEGACY_REL, np.zeros(2), {})
    primary = _write_raw_bundle(
        tmp_path / "skinned" / "bad.npz",
        np.array([5.0]),
        {"subject": {"hand_visual_backend": 7, "body_visual_backend": "skinned_cc0"}},
    )

    with pytest.warns(DeprecationWarning):
        res = resolve_bundle_with_legacy_fallback(
            primary,
            fallback,
            repo_root=tmp_path,
            legacy_assets_path=_legacy_cfg(tmp_path, [LEGACY_REL]),
        )

    assert res.used_legacy_fallback is True
    assert res.bundle_path == fallback.resolve()


def test_fallback_returns_primary_without_warning(tmp_path: Path) -> None:
    primary = _write_bundle(tmp_path / "skinned" / "driver.npz", np.array([2.0]))
    fallback = _write_bundle(tmp_path / LEGACY_REL, np.zeros(2), {})

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        res = resolve_bundle_with_legacy_fallback(
            primary,
            fallback,
            repo_root=tmp_path,
            legacy_assets_path=_legacy_cfg(tmp_path, [LEGACY_REL]),
        )

    assert res.bundle_path == primary.resolve()
    assert res.used_legacy_fallback is False


def test_fallback_warns_when_primary_missing(tmp_path: Path) -> None:
    fallback = _write_bundle(tmp_path / LEGACY_REL, np.zeros(2), {})

    with pytest.warns(DeprecationWarning, match="driver_v2_bundle"):
        res = resolve_bundle_with_legacy_fallback(
            tmp_path / "skinned" / "missing.npz",
            fallback,
            repo_root=tmp_path,
            legacy_assets_path=_legacy_cfg(tmp_path, [LEGACY_REL]),
        )

    assert res.bundle_path == fallback.resolve()
    assert res.used_legacy_fallback is True
    assert "missing" in res.reason


def test_fallback_raises_when_nothing_usable(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no usable"):
        resolve_bundle_with_legacy_fallback(
            tmp_path / "missing.npz",
            None,
            repo_root=tmp_path,
            legacy_assets_path=_legacy_cfg(tmp_path, []),
        )


def test_live_legacy_set_lists_the_current_demo_bundle() -> None:
    legacy = load_legacy_bundle_set(LEGACY_ASSETS)
    rel = default_match.DEMO_BUNDLE.relative_to(REPO_ROOT).as_posix()
    assert isinstance(legacy, frozenset)
    assert rel in legacy


def test_live_demo_resolution_flags_the_legacy_fallback() -> None:
    """Until the skinned demo bundle is committed, the explorer says so."""
    with pytest.warns(DeprecationWarning, match="legacy"):
        res = default_match.resolve_demo_bundle()
    assert res.used_legacy_fallback is True
    assert res.bundle_path == default_match.DEMO_BUNDLE.resolve()


@pytest.mark.xfail(
    strict=True,
    reason="#15648 plan item 4: skinned demo bundle not committed yet",
)
def test_live_demo_bundle_is_on_the_current_golfer_model() -> None:
    audit = audit_demo_bundle(
        default_match.DEMO_BUNDLE_SKINNED, REPO_ROOT, LEGACY_ASSETS
    )
    assert audit.max_abs_effort > MIN_NONZERO_EFFORT_ABS
