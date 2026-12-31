"""#17074: coarse tables must declare, and honour, their published lengths.

Both shipped coarse tables carry fractions that belong to a specific landmark
pair and length. Stating that pair and length, and refusing a row whose
declared length disagrees with the length its fractions are applied to, is the
guard that would have caught the hand row: Zatsiorsky-Seluyanov's 0.108 stature
hand length is wrist-to-third-fingertip, while the fractions it carried were
the wrist-to-third-metacarpal row's.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from anthropometrics.estimators._json_loader import (
    TRUNK_PART_INERTIA_SOURCE_KEY,
    load_ratio_table,
)

pytestmark = pytest.mark.unit

_RATIOS_DIR = (
    Path(__file__).resolve().parents[4]
    / "src"
    / "shared"
    / "python"
    / "anthropometrics"
    / "estimators"
    / "ratios"
)
_TABLES = sorted(_RATIOS_DIR.glob("*.json"))


def _row(**overrides: Any) -> dict[str, Any]:
    """Return one coarse segment row with the required declarations."""
    row: dict[str, Any] = {
        "mass_ratio": 0.1,
        "length_ratio": 0.25,
        "endpoints": "SJC-EJC",
        "published_length_ratio": 0.25,
        "com_proximal_ratio": 0.43,
        "gyration_radii": {"sagittal": 0.3, "transverse": 0.29, "longitudinal": 0.15},
    }
    row.update(overrides)
    return row


def _write(tmp_path: Path, row: dict[str, Any], **table: Any) -> Path:
    """Write a one-class coarse table containing *row*."""
    data: dict[str, Any] = {
        "method": "test_table",
        "table_kind": "coarse_eight_class",
        TRUNK_PART_INERTIA_SOURCE_KEY: "de Leva 1996 Table 4 UPT/MPT/LPT",
        "citation": "synthetic table used only by this test",
        "segments": {"upper_arm": row},
    }
    data.update(table)
    path = tmp_path / "table.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.mark.parametrize("path", _TABLES, ids=lambda p: p.name)
def test_shipped_tables_declare_every_published_length(path: Path) -> None:
    """Every row names its landmark pair and the length its fractions use."""
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data.get(TRUNK_PART_INERTIA_SOURCE_KEY), (
        f"{path.name} must declare {TRUNK_PART_INERTIA_SOURCE_KEY}"
    )
    for class_id, raw in data["segments"].items():
        if "gyration_radii" not in raw:
            continue
        assert raw.get("endpoints"), f"{path.name} {class_id} names no endpoints"
        assert raw["published_length_ratio"] == pytest.approx(
            raw["length_ratio"], abs=1.0e-3
        ), f"{path.name} {class_id} declares a length it does not use"


def test_zatsiorsky_hand_declares_the_row_matching_its_length() -> None:
    """The hand row's declared length is wrist-to-fingertip, not -knuckle."""
    data = json.loads((_RATIOS_DIR / "zatsiorsky_seluyanov_1985.json").read_text())
    hand = data["segments"]["hand"]
    assert hand["endpoints"] == "WJC-DAC3"
    assert hand["published_length_ratio"] == pytest.approx(0.107926, abs=1.0e-6)
    # Wrist-to-third-metacarpal fractions would put the CoM at 79 % of a
    # length that stops at the knuckles.
    assert hand["com_proximal_ratio"] < 0.5


def test_loader_rejects_a_declared_length_that_is_not_applied(
    tmp_path: Path,
) -> None:
    """Fractions pasted onto another paper's length are refused."""
    row = _row(published_length_ratio=0.049512)
    with pytest.raises(ValueError, match="published length"):
        load_ratio_table(_write(tmp_path, row))


def test_loader_rejects_a_gyration_fraction_above_one(tmp_path: Path) -> None:
    """A radius of gyration cannot exceed the segment length it scales."""
    row = _row(
        gyration_radii={"sagittal": 1.2, "transverse": 0.29, "longitudinal": 0.15}
    )
    with pytest.raises(ValueError, match="gyration fraction"):
        load_ratio_table(_write(tmp_path, row))


def test_loader_rejects_a_coarse_table_without_a_borrowed_inertia_source(
    tmp_path: Path,
) -> None:
    """An undeclared borrowing of interior trunk-part inertia is refused."""
    path = _write(tmp_path, _row())
    data = json.loads(path.read_text(encoding="utf-8"))
    del data[TRUNK_PART_INERTIA_SOURCE_KEY]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=TRUNK_PART_INERTIA_SOURCE_KEY):
        load_ratio_table(path)
