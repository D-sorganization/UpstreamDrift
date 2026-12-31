"""Sealed variant receipts record the base of their relative output path (#18181)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_matching.canonical_anchor_gate import (
    DEFAULT_BANDED_TOLERANCES,
    DEFAULT_REPLAY_CHECKPOINTS,
    SWING_EVENT_NAMES,
    CanonicalAnchorError,
    VariantEvaluationContext,
    _artifact_digest,
    evaluate_variant_against_anchor,
    verify_variant_artifact_dict,
)

pytestmark = pytest.mark.unit
REPO_ROOT = Path(__file__).resolve().parents[3]
REPO_SUBROOT = REPO_ROOT / "output"


def _receipt(
    allowed_root: Path | str | None, output_path: Path | str = "v.json"
) -> dict[str, Any]:
    deltas = {
        b.metric: 0.0 if b.metric == "event_time_delta_s" else 0.5 * b.max_abs_delta
        for b in DEFAULT_BANDED_TOLERANCES.bands
    }
    return evaluate_variant_against_anchor(
        variant_id="e2-output-base",
        controller_mode="rom_capped",
        limits_enabled=True,
        output_path=output_path,
        event_indices=dict(
            zip(SWING_EVENT_NAMES, DEFAULT_REPLAY_CHECKPOINTS, strict=True)
        ),
        measured_deltas=deltas,
        context=VariantEvaluationContext(allowed_root=allowed_root),
    ).to_dict()


def _resigned(payload: dict[str, Any], **changes: Any) -> dict[str, Any]:
    forged = {**payload, **changes}
    forged["artifact_sha256"] = _artifact_digest(forged)
    return forged


def test_receipt_sealed_under_subfolder_is_refused_without_that_root() -> None:
    payload = _receipt(REPO_SUBROOT)
    verify_variant_artifact_dict(payload, allowed_root=REPO_SUBROOT)
    for other_root in (None, REPO_ROOT, REPO_SUBROOT / "nested"):
        with pytest.raises(CanonicalAnchorError, match="output_base"):
            verify_variant_artifact_dict(payload, allowed_root=other_root)


def test_receipt_sealed_at_repo_root_is_refused_under_a_subfolder() -> None:
    payload = _receipt(None)
    # An omitted root and an explicit repository root name the same base.
    verify_variant_artifact_dict(payload, allowed_root=None)
    verify_variant_artifact_dict(payload, allowed_root=REPO_ROOT)
    with pytest.raises(CanonicalAnchorError, match="output_base"):
        verify_variant_artifact_dict(payload, allowed_root=REPO_SUBROOT)


def test_resigned_forged_or_malformed_base_is_refused() -> None:
    payload = _receipt(REPO_SUBROOT)
    forged = _resigned(payload, output_base=_receipt(None)["output_base"])
    with pytest.raises(CanonicalAnchorError, match="output_base"):
        verify_variant_artifact_dict(forged, allowed_root=REPO_SUBROOT)
    for bad in (None, True, 1, "", "repo:output/", ["repo:output"], "repo:é"):
        with pytest.raises(CanonicalAnchorError, match="output_base"):
            verify_variant_artifact_dict(
                _resigned(payload, output_base=bad), allowed_root=REPO_SUBROOT
            )


def test_base_is_covered_by_the_digest_and_required() -> None:
    payload = _receipt(REPO_SUBROOT)
    unsigned = {**payload, "output_base": _receipt(None)["output_base"]}
    with pytest.raises(CanonicalAnchorError, match="artifact_sha256"):
        verify_variant_artifact_dict(unsigned)
    baseless = {k: v for k, v in payload.items() if k != "output_base"}
    with pytest.raises(CanonicalAnchorError, match="output_base"):
        verify_variant_artifact_dict(_resigned(baseless), allowed_root=REPO_SUBROOT)


def test_recorded_base_never_contains_an_absolute_host_path(tmp_path: Path) -> None:
    assert _receipt(None)["output_base"] == "repo:."
    assert _receipt(REPO_SUBROOT)["output_base"] == "repo:output"
    external = tmp_path / "workspace"
    payload = _receipt(external)
    assert payload["output_base"].startswith("external-sha256:")
    assert str(tmp_path) not in json.dumps(payload)
    verify_variant_artifact_dict(payload, allowed_root=external)
    with pytest.raises(CanonicalAnchorError, match="output_base"):
        verify_variant_artifact_dict(payload, allowed_root=tmp_path / "elsewhere")


@pytest.mark.parametrize("bad_root", [True, 3, b"output", "out\x00put", "", "  "])
def test_invalid_allowed_root_is_refused(bad_root: Any) -> None:
    with pytest.raises(CanonicalAnchorError, match="allowed_root"):
        _receipt(bad_root)
    with pytest.raises(CanonicalAnchorError, match="allowed_root"):
        verify_variant_artifact_dict(_receipt(None), allowed_root=bad_root)
