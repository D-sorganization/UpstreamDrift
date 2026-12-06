"""TDD tests for the pinned Rajagopal2016 80-muscle inventory gate (#15793 A5)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.engines.physics_engines.opensim.python.motion_matching import (
    rajagopal_muscle_inventory as rmi,
)

pytestmark = [pytest.mark.unit]

_MUSCLE = "Millard2012EquilibriumMuscle"


def _osim(
    tmp_path: Path,
    muscles: tuple[tuple[str, str], ...],
    bodies: tuple[tuple[str, float, str, str], ...] = (),
) -> Path:
    """Write a minimal OpenSim 4 document with the given forces and bodies."""
    forces = "".join(f'<{cls} name="{n}"/>' for n, cls in muscles)
    forces += '<CoordinateActuator name="lumbar_ext"/>'
    body_xml = "".join(
        f'<Body name="{n}"><mass>{m!r}</mass><mass_center>{c}</mass_center>'
        f"<inertia>{i}</inertia></Body>"
        for n, m, c, i in bodies
    )
    xml = (
        '<?xml version="1.0" encoding="UTF-8" ?>'
        '<OpenSimDocument Version="40000"><Model name="raj">'
        f"<BodySet><objects>{body_xml}</objects></BodySet>"
        f"<ForceSet><objects>{forces}</objects></ForceSet>"
        "</Model></OpenSimDocument>"
    )
    path = tmp_path / "raj.osim"
    path.write_text(xml, encoding="utf-8")
    return path


def _pinned() -> tuple[tuple[str, str], ...]:
    return tuple((n, _MUSCLE) for n in rmi.RAJAGOPAL2016_MUSCLE_INVENTORY)


def test_pinned_inventory_is_80_unique_bilateral_muscles() -> None:
    """The pinned Rajagopal2016 inventory is 40 stems mirrored on both sides."""
    inv = rmi.RAJAGOPAL2016_MUSCLE_INVENTORY
    assert len(inv) == rmi.EXPECTED_MUSCLE_COUNT == 80
    assert len(set(inv)) == 80
    right = {n[:-2] for n in inv if n.endswith("_r")}
    left = {n[:-2] for n in inv if n.endswith("_l")}
    assert right == left and len(right) == 40
    assert len(rmi.RAJAGOPAL2016_RESERVE_ACTUATORS) == 17
    assert len(rmi.RAJAGOPAL2016_SHA256) == 64


def test_inventory_passes_on_exact_pinned_set(tmp_path: Path) -> None:
    """A model carrying exactly the pinned 80 muscles passes the inventory gate."""
    rep = rmi.verify_muscle_inventory(_osim(tmp_path, _pinned()))
    assert rep.passed and rep.violations == ()
    assert rep.muscle_count == 80
    assert dict(rep.muscle_classes) == {_MUSCLE: 80}
    assert rep.missing == rep.unexpected == rep.duplicates == rep.unpaired == ()


def test_inventory_fails_closed_on_every_deviation(tmp_path: Path) -> None:
    """Missing, extra, duplicate, unpaired, and wrong-class muscles all fail."""
    base = list(_pinned())
    dropped = tuple(m for m in base if m[0] != "soleus_l")
    rep = rmi.verify_muscle_inventory(_osim(tmp_path, dropped))
    assert not rep.passed
    assert rep.missing == ("soleus_l",) and rep.unpaired == ("soleus_r",)
    assert "muscle_count:79!=80" in rep.violations

    extra = (*base, ("bogus_r", _MUSCLE))
    rep = rmi.verify_muscle_inventory(_osim(tmp_path, extra))
    assert rep.unexpected == ("bogus_r",) and not rep.passed

    dup = (*base, base[0])
    rep = rmi.verify_muscle_inventory(_osim(tmp_path, dup))
    assert rep.duplicates == (base[0][0],) and not rep.passed

    swapped = (("addbrev_r", "Thelen2003Muscle"), *base[1:])
    rep = rmi.verify_muscle_inventory(_osim(tmp_path, swapped))
    assert "muscle_class:Thelen2003Muscle" in rep.violations and not rep.passed


def test_inventory_fails_closed_on_unreadable_model(tmp_path: Path) -> None:
    """A missing or malformed file yields a failed report, never a pass."""
    rep = rmi.verify_muscle_inventory(tmp_path / "absent.osim")
    assert not rep.passed and rep.violations == ("missing_file",)
    bad = tmp_path / "bad.osim"
    bad.write_text("<OpenSimDocument><Model", encoding="utf-8")
    rep = rmi.verify_muscle_inventory(bad)
    assert not rep.passed and rep.violations == ("xml_parse_error",)


def test_inventory_rejects_malformed_expected_set(tmp_path: Path) -> None:
    """The expected inventory must be non-empty unique strings."""
    path = _osim(tmp_path, _pinned())
    for bad in ((), ("a", "a"), ("a", " ")):
        with pytest.raises(ValueError):
            rmi.verify_muscle_inventory(path, expected=bad)


def test_source_digest_pin(tmp_path: Path) -> None:
    """Only a byte-identical Rajagopal2016.osim passes the provenance pin."""
    path = tmp_path / "Rajagopal2016.osim"
    path.write_bytes(b"not the published model")
    with pytest.raises(ValueError, match="sha256"):
        rmi.verify_rajagopal_source_digest(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert rmi.verify_rajagopal_source_digest(path, expected_sha256=digest) == digest
    with pytest.raises(ValueError):
        rmi.verify_rajagopal_source_digest(tmp_path / "absent.osim")
