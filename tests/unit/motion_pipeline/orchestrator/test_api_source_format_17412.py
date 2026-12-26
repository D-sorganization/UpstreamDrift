"""Unit tests for RW3 HTTP 422 propagation and source format descriptions (#17412)."""

from __future__ import annotations

import json

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src.shared.python.motion_pipeline import api as api_mod  # noqa: E402
from src.shared.python.motion_pipeline.sources.registry import (  # noqa: E402
    registered_adapters,
)
from src.shared.python.motion_pipeline.sources.rw3_adapter import (  # noqa: E402
    UnverifiedRW3SchemaError,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("fmt", ["auto", "passthrough"])
def test_validate_source_format_allows_auto_modes(fmt: str) -> None:
    assert api_mod._validate_source_format(fmt) is None


def test_validate_source_format_rejects_unknown_format() -> None:
    with pytest.raises(HTTPException) as exc_info:
        api_mod._validate_source_format("nonexistent_fmt_xyz")
    assert exc_info.value.status_code == 400


def test_source_format_description_matches_pipeline_request_and_registry() -> None:
    desc = api_mod._SOURCE_FORMAT_DESCRIPTION
    assert api_mod.PipelineRequest.model_fields["source_format"].description == desc
    lowered = desc.lower()
    for adapter_cls in registered_adapters():
        assert adapter_cls.format_name.lower() in lowered, (
            f"Registered format {adapter_cls.format_name!r} missing from description"
        )
    assert "auto" in lowered
    assert "passthrough" in lowered


@pytest.mark.parametrize("source_format", ["rw3", "auto"])
def test_run_endpoint_returns_422_for_rw3_upload(source_format: str) -> None:
    client = TestClient(api_mod.create_app())
    resp = client.post(
        "/api/v1/motion-pipeline/run",
        files={
            "file": (
                "sample.rw3",
                b"SYNTHETIC_RW3_PLACEHOLDER",
                "application/octet-stream",
            )
        },
        data={"source_format": source_format},
    )
    assert resp.status_code == 422, f"body={resp.text}"
    assert "rw3" in resp.json()["detail"].lower()


@pytest.mark.parametrize("source_format", ["rw3", "auto"])
def test_run_config_endpoint_returns_422_for_rw3_upload(source_format: str) -> None:
    client = TestClient(api_mod.create_app())
    resp = client.post(
        "/api/v1/motion-pipeline/run-config",
        files={
            "file": (
                "sample.rw3",
                b"SYNTHETIC_RW3_PLACEHOLDER",
                "application/octet-stream",
            )
        },
        data={"config": json.dumps({"source_format": source_format})},
    )
    assert resp.status_code == 422, f"body={resp.text}"
    assert "rw3" in resp.json()["detail"].lower()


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
