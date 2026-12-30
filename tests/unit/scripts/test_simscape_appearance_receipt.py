"""R9c (#12690): the MATLAB R2025b run of ``test_gs3dx_appearance`` is receipted.

``gs3dx_appearance_receipt.m`` runs the GS3DX appearance unittest in MATLAB and
writes a JSON receipt under the Simscape appearance evidence folder. These
headless tests pin the receipt contract (DbC) and that the committed receipt
belongs to the committed appearance file: an R2026a run, a skipped or failed
case, or a re-exported appearance file without a fresh MATLAB run is rejected.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT = REPO_ROOT / "scripts" / "export_simscape_appearance.py"
_EVIDENCE = (
    REPO_ROOT / "docs/development/full_body_models/evidence/appearance/engines/simscape"
)
_RECEIPT = _EVIDENCE / "r9c_test_gs3dx_appearance_receipt.json"
_RENDER_RECEIPT = _EVIDENCE / "r9c_simscape_appearance_render_receipt.json"
_MUJOCO_DIR = (
    REPO_ROOT
    / "docs/development/full_body_models/evidence/appearance/shared_appearance_spec"
)
_TOOLS = (
    REPO_ROOT
    / "src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/exploratory_gs3dx/tools"
)
_RUNNER = _TOOLS / "gs3dx_appearance_receipt.m"
_RENDER_RUNNER = _TOOLS / "gs3dx_appearance_render.m"


@pytest.fixture(scope="module")
def exporter() -> Any:
    spec = importlib.util.spec_from_file_location("export_simscape_appearance", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def committed_text(exporter: Any) -> str:
    return exporter.DEFAULT_OUTPUT.read_bytes().decode("utf-8")


def _valid(exporter: Any, text: str) -> dict[str, Any]:
    return {
        "schema_version": exporter.RECEIPT_SCHEMA_VERSION,
        "issue": 12690,
        "matlab_release": "2025b",
        "model": "GS3DX_Human",
        "appearance_sha256": exporter.appearance_sha256(text),
        "tests": [
            {"name": n, "passed": True, "failed": False, "incomplete": False}
            for n in exporter.REQUIRED_MATLAB_TESTS
        ],
    }


def test_sha256_ignores_line_endings(exporter: Any) -> None:
    assert exporter.appearance_sha256("a\r\nb\n") == exporter.appearance_sha256(
        "a\nb\n"
    )
    assert len(exporter.appearance_sha256("x")) == 64


def test_valid_receipt_passes(exporter: Any, committed_text: str) -> None:
    exporter.validate_receipt(_valid(exporter, committed_text), committed_text)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda r: r.update(schema_version="simscape-appearance-receipt/v0"), "schema"),
        (lambda r: r.update(matlab_release="2026a"), "R2025b"),
        (lambda r: r.update(appearance_sha256="0" * 64), "stale"),
        (lambda r: r["tests"].pop(), "missing"),
        (lambda r: r["tests"][0].update(passed=False, failed=True), "did not pass"),
        (lambda r: r["tests"][1].update(passed=False, incomplete=True), "did not pass"),
        (lambda r: r.pop("tests"), "missing"),
    ],
)
def test_bad_receipts_are_rejected(
    exporter: Any, committed_text: str, mutate: Any, match: str
) -> None:
    receipt = copy.deepcopy(_valid(exporter, committed_text))
    mutate(receipt)
    with pytest.raises(ValueError, match=match):
        exporter.validate_receipt(receipt, committed_text)


def test_runner_writes_the_receipt_contract(exporter: Any) -> None:
    code = _RUNNER.read_text(encoding="utf-8")
    assert exporter.RECEIPT_SCHEMA_VERSION in code
    assert "test_gs3dx_appearance" in code
    assert "version('-release')" in code
    assert "SHA-256" in code


def test_committed_receipt_is_r2025b_and_current(
    exporter: Any, committed_text: str
) -> None:
    """The receipt on main was produced in R2025b against today's appearance file."""
    receipt = json.loads(_RECEIPT.read_text(encoding="utf-8"))
    exporter.validate_receipt(receipt, committed_text)


def _sample_png(path: Path, width: int = 96, height: int = 72) -> None:
    from PIL import Image

    img = Image.new("RGB", (width, height), (245, 245, 245))
    img.putpixel((width // 2, height // 2), (40, 80, 140))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")


def _valid_render(exporter: Any, text: str, root: Path) -> dict[str, Any]:
    views: list[dict[str, Any]] = []
    for view in exporter.REQUIRED_RENDER_VIEWS:
        sim, mj, cmp_p = f"sim/{view}.png", f"mj/{view}.png", f"sim/cmp_{view}.png"
        _sample_png(root / sim)
        _sample_png(root / mj)
        exporter.compose_side_by_side(root / sim, root / mj, root / cmp_p, "Sim", "MJ")
        h = exporter.file_sha256
        views.append(
            {
                "view": view,
                "simscape_still": sim,
                "simscape_sha256": h(root / sim),
                "width_px": 96,
                "height_px": 72,
                "mujoco_still": mj,
                "mujoco_sha256": h(root / mj),
                "mujoco_label": exporter.MUJOCO_STILL_LABEL,
                "comparison_still": cmp_p,
                "comparison_sha256": h(root / cmp_p),
            }
        )
    return {
        "schema_version": exporter.RENDER_RECEIPT_SCHEMA_VERSION,
        "issue": 12690,
        "matlab_release": "2025b",
        "appearance_sha256": exporter.appearance_sha256(text),
        "chest_ml_over_ap": 1.38,
        "pelvis_ml_over_ap": 1.42,
        "views": views,
    }


def test_compose_side_by_side_and_preconditions(exporter: Any, tmp_path: Path) -> None:
    left, right, out = tmp_path / "l.png", tmp_path / "r.png", tmp_path / "out.png"
    _sample_png(left, 120, 90)
    _sample_png(right, 120, 90)
    w, h = exporter.compose_side_by_side(left, right, out, "Simscape", "MuJoCo")
    assert w > 240 and h > 90 and exporter.read_png_dimensions(out) == (w, h)
    with pytest.raises(ValueError, match="missing"):
        exporter.compose_side_by_side(tmp_path / "nope.png", right, out, "A", "B")
    with pytest.raises(ValueError, match="label"):
        exporter.compose_side_by_side(left, right, out, "", "B")


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda r, _: r.update(schema_version="bad/v0"), "schema"),
        (lambda r, _: r.update(matlab_release="2026a"), "R2025b"),
        (lambda r, _: r.update(appearance_sha256="0" * 64), "stale"),
        (lambda r, _: r.update(chest_ml_over_ap=0.95), "chest_ml_over_ap"),
        (lambda r, _: r.update(pelvis_ml_over_ap=1.0), "pelvis_ml_over_ap"),
        (lambda r, _: r.update(chest_ml_over_ap=True), "chest_ml_over_ap"),
        (lambda r, _: r["views"].pop(), "missing"),
        (lambda r, _: r["views"][0].update(simscape_sha256="f" * 64), "sha256"),
        (lambda r, _: r["views"][0].update(comparison_sha256="e" * 64), "sha256"),
        (lambda r, _: r["views"][0].update(width_px=32), "dimensions"),
        (lambda r, _: r["views"][0].pop("mujoco_label"), "label"),
        (lambda r, p: (p / r["views"][0]["simscape_still"]).unlink(), "missing"),
    ],
)
def test_bad_render_receipts_are_rejected(
    exporter: Any, committed_text: str, tmp_path: Path, mutate: Any, match: str
) -> None:
    receipt = copy.deepcopy(_valid_render(exporter, committed_text, tmp_path))
    mutate(receipt, tmp_path)
    with pytest.raises(ValueError, match=match):
        exporter.validate_render_receipt(receipt, committed_text, repo_root=tmp_path)


def test_blank_still_and_committed_render_evidence(
    exporter: Any, committed_text: str, tmp_path: Path
) -> None:
    from PIL import Image

    receipt = _valid_render(exporter, committed_text, tmp_path)
    blank = tmp_path / receipt["views"][0]["simscape_still"]
    Image.new("RGB", (96, 72), (255, 255, 255)).save(blank, format="PNG")
    receipt["views"][0]["simscape_sha256"] = exporter.file_sha256(blank)
    with pytest.raises(ValueError, match="blank"):
        exporter.validate_render_receipt(receipt, committed_text, repo_root=tmp_path)

    code = _RENDER_RUNNER.read_text(encoding="utf-8")
    for tok in (
        exporter.RENDER_RECEIPT_SCHEMA_VERSION,
        "version('-release')",
        "gs3dx_apply_appearance",
        "gs3dx_render",
    ):
        assert tok in code
    live = json.loads(_RENDER_RECEIPT.read_text(encoding="utf-8"))
    exporter.validate_render_receipt(live, committed_text, repo_root=REPO_ROOT)
    assert all(
        (REPO_ROOT / v["mujoco_still"]).parent == _MUJOCO_DIR for v in live["views"]
    )
