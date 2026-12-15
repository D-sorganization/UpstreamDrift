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
_RECEIPT = (
    REPO_ROOT / "docs/development/full_body_models/evidence/appearance/engines"
    "/simscape/r9c_test_gs3dx_appearance_receipt.json"
)
_RUNNER = (
    REPO_ROOT / "src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab"
    "/exploratory_gs3dx/tools/gs3dx_appearance_receipt.m"
)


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
