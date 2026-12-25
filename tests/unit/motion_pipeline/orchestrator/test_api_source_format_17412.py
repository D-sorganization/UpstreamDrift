"""Unit tests for cold-import source format validation and RW3 HTTP 422 (#17412)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi import HTTPException  # noqa: E402

from src.shared.python.motion_pipeline import api as api_mod  # noqa: E402
from src.shared.python.motion_pipeline.sources.rw3_adapter import (  # noqa: E402
    UnverifiedRW3SchemaError,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_validate_source_format_registers_adapters_on_cold_import() -> None:
    """Calling ``_validate_source_format`` cold must register built-in adapters."""
    probe = (
        "import sys; "
        "from pathlib import Path; "
        f"root = Path({str(REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root)); "
        "from src.shared.python.motion_pipeline import api as api_mod; "
        "mod_path = Path(api_mod.__file__).resolve(); "
        "assert mod_path.is_relative_to(root), f'{mod_path} outside {root}'; "
        "api_mod._validate_source_format('c3d'); "
        "api_mod._validate_source_format('rw3')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


@pytest.mark.parametrize("fmt", ["auto", "passthrough"])
def test_validate_source_format_allows_auto_modes(fmt: str) -> None:
    assert api_mod._validate_source_format(fmt) is None


def test_validate_source_format_rejects_unknown_format() -> None:
    with pytest.raises(HTTPException) as exc_info:
        api_mod._validate_source_format("nonexistent_fmt_xyz")
    assert exc_info.value.status_code == 400


def test_source_format_description_mentions_rw3() -> None:
    assert "rw3" in api_mod._SOURCE_FORMAT_DESCRIPTION.lower()


def test_raise_http_maps_unverified_rw3_to_422() -> None:
    with pytest.raises(HTTPException) as exc_info:
        api_mod._raise_http_for_pipeline_error(
            "req-1", UnverifiedRW3SchemaError("unverified schema")
        )
    assert exc_info.value.status_code == 422


def test_raise_http_keeps_value_error_400_and_runtime_error_500() -> None:
    with pytest.raises(HTTPException) as val_exc:
        api_mod._raise_http_for_pipeline_error("req-2", ValueError("bad input"))
    assert val_exc.value.status_code == 400

    with pytest.raises(HTTPException) as rt_exc:
        api_mod._raise_http_for_pipeline_error("req-3", RuntimeError("boom"))
    assert rt_exc.value.status_code == 500
