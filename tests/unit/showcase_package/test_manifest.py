"""One fit, club and golfer model per package (#18409)."""

from __future__ import annotations

import json

import pytest

from scripts.showcase_package import manifest

pytestmark = pytest.mark.unit


def receipt(root, part, **change):
    values = {"part": part, "fit": "aa", "club": "iron", "golfer": "g1"} | change
    (root / part).mkdir(parents=True, exist_ok=True)
    (root / part / manifest.RECEIPT).write_text(json.dumps(values))


def test_matching_package_passes(tmp_path) -> None:
    for part in ("golfer", "kinetics"):
        receipt(tmp_path, part)
    assert manifest.check_package(tmp_path, ("golfer", "kinetics")) == []


@pytest.mark.parametrize("key", ["fit", "club", "golfer"])
def test_any_mismatch_or_missing_part_fails(tmp_path, key) -> None:
    receipt(tmp_path, "golfer")
    receipt(tmp_path, "kinetics", **{key: "other"})
    assert any(
        key in p for p in manifest.check_package(tmp_path, ("golfer", "kinetics"))
    )
    assert any(
        "features" in p
        for p in manifest.check_package(tmp_path, ("features", "golfer"))
    )


def test_receipt_records_the_fit_and_renderer_content(tmp_path) -> None:
    fit = tmp_path / "fit.npz"
    fit.write_bytes(b"one")
    first = manifest.write_receipt(tmp_path / "golfer", "golfer", fit, "iron", [fit])
    fit.write_bytes(b"two")
    second = manifest.write_receipt(tmp_path / "golfer", "golfer", fit, "iron", [fit])
    assert first["fit"] != second["fit"]
    with pytest.raises(ValueError):
        manifest.write_receipt(tmp_path, "golfer", fit, "iron", [])


def test_command_line_stamps_copies_and_fails_a_mismatched_package(tmp_path) -> None:
    fit = tmp_path / "fit.npz"
    fit.write_bytes(b"fit")
    frames, pkg = str(tmp_path / "frames"), tmp_path / "pkg"
    assert manifest.main(["receipt", frames, "frames", str(fit), "iron", str(fit)]) == 0
    for part in ("golfer", "kinetics"):
        assert manifest.main(["copy", frames, str(pkg / part), part]) == 0
    assert manifest.main(["check", str(pkg), "golfer", "kinetics"]) == 0
    assert manifest.main(["check", str(pkg), "features"]) == 1
