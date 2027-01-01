from dataclasses import asdict
import json
import pytest

from src.shared.python.momentum.core import synthetic_fixture


@pytest.mark.unit
def test_wire_contract():
    payload = synthetic_fixture()
    wire = json.loads(json.dumps(asdict(payload), allow_nan=False))
    assert wire["version"] == 1 and wire["synthetic"]
    frame = wire["frames"][0]
    assert list(frame["groups"]) == ["legs", "hips", "torso", "arms", "club"]
    assert set(frame["whole"]["angular"]) == {"group_com", "system_com"}
    assert not frame["interfaces"]["hands"].get("determinable", True)
