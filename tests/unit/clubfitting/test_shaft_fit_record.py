"""Offline contract for synthetic shaft EI records."""

import ast
import hashlib
import json
import math
from dataclasses import astuple
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.clubfitting import shaft_fit_record as sf

pytestmark = pytest.mark.unit


def test_module_boundary() -> None:
    allowed = {"math", "dataclasses", "types", "typing", "hashlib", "json"}
    for n in ast.walk(ast.parse(Path(sf.__file__).read_text(encoding="utf8"))):
        assert not isinstance(n, ast.Assert)
        if isinstance(n, ast.Call):
            assert getattr(n.func, "id", "") != "print"
        if isinstance(n, ast.Import):
            assert all(a.name in allowed for a in n.names)
        if isinstance(n, ast.ImportFrom):
            assert n.module in allowed and not n.level


def test_archetypes() -> None:
    assert tuple(sf.CANONICAL_FLEX_ARCHETYPES) == sf.FLEX_CLASSES
    previous = (math.inf,) * 8
    for r in sf.CANONICAL_FLEX_ARCHETYPES.values():
        assert r.ei_profile.stations_m == (0, 0.28575, 0.5715, 0.85725, 1.143)
        current = r.ei_profile.ei_nm2 + astuple(r.zone_summary)
        assert all(a > b for a, b in zip(previous, current, strict=True))
        previous = current


def test_piecewise_linear_means_and_codec() -> None:
    r = sf.extract_shaft_fit_record(
        record_id="test",
        flex_class="regular",
        stations_m=(-0.0, 0.5, 3.0),
        ei_nm2=(2.0, 8.0, 3.0),
        provenance=sf.FixtureProvenance("fixture", "a" * 64, "1"),
    )
    assert math.copysign(1, r.ei_profile.stations_m[0]) == 1
    assert astuple(r.zone_summary) == pytest.approx((6.25, 6, 4), rel=1e-12, abs=0)
    assert (
        sf.ShaftFitRecord.from_json(r.to_json())
        == sf.ShaftFitRecord.from_dict(r.to_dict())
        == r
    )
    d = r.to_dict()
    d["zone_summary"]["mid_nm2"] = 42.0
    d.pop("content_hash")
    d["content_hash"] = hashlib.sha256(
        json.dumps(d, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    with pytest.raises(sf.ShaftFitRecordError, match="zone"):
        sf.ShaftFitRecord.from_dict(d)


@pytest.mark.parametrize(
    ("key", "value", "code"),
    [
        ("schema_version", True, "TYPE_BOOL_REJECTED"),
        ("schema_version", 2, "SCHEMA_VERSION_UNSUPPORTED"),
        ("record_id", 3, "INVALID_TYPE"),
        ("record_id", "tamper", "CONTENT_HASH_MISMATCH"),
        ("flex_class", None, "UNKNOWN_FLEX_CLASS"),
        ("source_sha256", sf.EMPTY_SHA256, "INVALID_DIGEST"),
        ("stations_m", [0.0, False], "TYPE_BOOL_REJECTED"),
        ("stations_m", [-1.0, 1.0], "NON_MONOTONIC_STATIONS"),
        ("stations_m", [1.0, 1.0], "NON_MONOTONIC_STATIONS"),
        ("ei_nm2", [1.0], "PROFILE_LENGTH_MISMATCH"),
        ("ei_nm2", [1.0, 0.0], "NON_POSITIVE_STIFFNESS"),
        ("ei_nm2", [1.0, True], "TYPE_BOOL_REJECTED"),
        ("ei_nm2", [1.0, "2"], "INVALID_TYPE"),
        *(
            ("ei_nm2", [1.0, x], "NON_FINITE_VALUE")
            for x in (math.nan, math.inf, -math.inf, 10**400)
        ),
    ],
)
def test_schema(key: str, value: Any, code: str) -> None:
    d = sf.CANONICAL_FLEX_ARCHETYPES["regular"].to_dict()
    d["ei_profile"] = {"stations_m": [0.0, 1.0], "ei_nm2": [2.0, 1.0]}
    target = next(m for m in (d, d["ei_profile"], d["provenance"]) if key in m)
    target[key] = value
    with pytest.raises(sf.ShaftFitRecordError) as err:
        sf.ShaftFitRecord.from_dict(d)
    assert err.value.code == code


def test_payload_limits() -> None:
    cycle: dict[str, Any] = {}
    cycle["self"] = cycle
    deep: dict[str, Any] = {}
    for _ in range(20):
        deep = {"nested": deep}
    for value in (cycle, deep):
        with pytest.raises(sf.ShaftFitRecordError) as err:
            sf.ShaftFitRecord.from_dict(value)
        assert err.value.code == "DEPTH_OR_CYCLE_LIMIT"
    with pytest.raises(sf.ShaftFitRecordError) as err:
        sf.ShaftFitRecord.from_json('{"value":NaN}')
    assert err.value.code == "NON_FINITE_VALUE"
