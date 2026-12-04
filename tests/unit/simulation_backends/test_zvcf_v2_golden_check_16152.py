"""``zvcf_v2_golden --check`` tolerates rounding noise, not drift (#16152).

The P4 golden is regenerated with LAPACK, so the last bits of a float differ
between machines (about 2e-14 on numpy 2.5 / Python 3.13). ``--check`` must
compare structure and non-float fields exactly and floats at the contract
tolerance, the same rule as the freshness test, and still fail on real drift.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from tests.unit.simulation_backends import zvcf_v2_golden as golden

pytestmark = [pytest.mark.unit, pytest.mark.scientific]


def _perturb(value: Any, rel: float) -> Any:
    """Scale every float by ``1 + rel``; keep strings and structure as is."""
    if isinstance(value, dict):
        return {key: _perturb(item, rel) for key, item in value.items()}
    if isinstance(value, list):
        return [_perturb(item, rel) for item in value]
    if isinstance(value, float):
        return value * (1.0 + rel) + rel * 1e-3
    return value


def _check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, doc: Any) -> int:
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(golden, "GOLDEN_PATH", path)
    return golden.main(["--check"])


def test_check_passes_on_checked_in_golden() -> None:
    assert golden.main(["--check"]) == 0


def test_check_tolerates_cross_platform_rounding_noise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    noisy = _perturb(golden.build_payload(), 1e-13)
    assert _check(tmp_path, monkeypatch, noisy) == 0


def test_check_fails_on_numeric_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drifted = _perturb(golden.build_payload(), 1e-8)
    assert _check(tmp_path, monkeypatch, drifted) == 1


@pytest.mark.parametrize(
    "mutate",
    [
        lambda doc: doc.update(schema="upstreamdrift.zvcf_v2.golden/2"),
        lambda doc: doc["identifiers"].update(zvcf="zvcf/1"),
        lambda doc: doc["cases"].pop(),
        lambda doc: doc["cases"][0]["expected"].pop("zvbl"),
        lambda doc: doc["cases"][2]["expected"]["ztcf"].pop(),
        lambda doc: doc["cases"][0].update(name="renamed"),
        lambda doc: doc["cases"][1]["expected"]["drift"].update(extra=[0.0]),
        lambda doc: doc["cases"][0]["inputs"].update(tau="3.5"),
    ],
    ids=[
        "schema",
        "identifier",
        "case-removed",
        "key-removed",
        "shape",
        "case-name",
        "key-added",
        "type",
    ],
)
def test_check_fails_closed_on_structural_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutate: Any
) -> None:
    doc = copy.deepcopy(golden.build_payload())  # IDENTIFIERS is shared
    mutate(doc)
    assert _check(tmp_path, monkeypatch, doc) == 1


def test_stale_paths_names_the_drifted_entry() -> None:
    fresh = golden.build_payload()
    stored = golden.build_payload()
    stored["cases"][0]["expected"]["zvcf"][0] += 1e-6
    assert golden.stale_paths(stored, fresh) == ["cases[0].expected.zvcf[0]"]
