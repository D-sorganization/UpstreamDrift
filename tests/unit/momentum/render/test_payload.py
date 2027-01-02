"""Tests for loading the momentum payload from JSON."""

import dataclasses
import json

import pytest

from src.shared.python.momentum.core import synthetic_fixture
from src.shared.python.momentum.render.payload import load_payload

pytestmark = pytest.mark.unit


def test_json_round_trip(tmp_path) -> None:
    payload = synthetic_fixture(5)
    path = tmp_path / "p.json"
    path.write_text(json.dumps(dataclasses.asdict(payload)), encoding="utf-8")
    loaded = load_payload(path)
    frame = loaded.frames[2]
    assert frame.time == payload.frames[2].time
    assert frame.groups["legs"].angular["system_com"].trend in (-1, 0, 1)
    assert loaded.h_ref == payload.h_ref
    assert frame.interfaces["hands"].determinable is False


def test_wrong_version_is_rejected(tmp_path) -> None:
    path = tmp_path / "p.json"
    path.write_text('{"version": 2, "frames": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        load_payload(path)
