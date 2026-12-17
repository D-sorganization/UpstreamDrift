"""ADR-0062 D5 capability declaration for the Simscape adapter (#16152, P2).

The ADR's engine audit names the Simscape adapter ``unsupported``: ZTCF and
ZVCF are still deferred to MATLAB (#4006), so it cannot certify ``zvcf/2``.
An ``unsupported`` adapter raises a typed error. It never returns
``M^-1 tau``, a ``zvcf/1`` value or zeros, and the old ``compute_zvcf`` call
site is renamed to the rest baseline ``compute_zvbl`` with no silent alias.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.engines.simscape._errors import (
    SimscapeStateError,
    SimscapeUnsupportedOperationError,
)
from src.engines.simscape.adapter import SimscapeAdapter
from src.shared.python.simulation_backends.zvcf_v2 import (
    AdapterCapability,
    UnsupportedCounterfactualError,
    ZvcfContractError,
    ZvcfUnsupportedError,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_ADR = (
    Path(__file__).resolve().parents[3]
    / "docs"
    / "adr"
    / "0062-canonical-zvcf-v2-affine-decomposition.md"
)


@pytest.fixture(autouse=True)
def _force_no_matlab(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UD_SIMSCAPE_FORCE_NO_MATLAB", "1")


@pytest.fixture
def loaded(tmp_path: Path) -> SimscapeAdapter:
    slx = tmp_path / "GolfSwing3D_Kinetic.slx"
    slx.write_bytes(b"PK\x03\x04")
    (tmp_path / "PolynomialInputValues.mat").write_bytes(b"\x00")
    adapter = SimscapeAdapter()
    adapter.load_from_path(str(slx))
    return adapter


def _zeros(adapter: SimscapeAdapter) -> np.ndarray:
    return np.zeros(adapter.dof)


def test_adr_names_simscape_unsupported() -> None:
    text = " ".join(_ADR.read_text(encoding="utf-8").split())
    assert "(`src/engines/simscape/adapter.py`)" in text
    assert "#4006 and is `unsupported`" in text


def test_capability_is_unsupported_before_and_after_load(
    loaded: SimscapeAdapter,
) -> None:
    assert SimscapeAdapter().counterfactual_capability() is (
        AdapterCapability.UNSUPPORTED
    )
    assert loaded.counterfactual_capability() is AdapterCapability.UNSUPPORTED


def test_zvcf_v2_raises_the_typed_refusal(loaded: SimscapeAdapter) -> None:
    q = _zeros(loaded)
    with pytest.raises(ZvcfUnsupportedError) as excinfo:
        loaded.compute_zvcf_v2(q, q, np.ones(loaded.dof))
    assert isinstance(excinfo.value, UnsupportedCounterfactualError)
    assert not isinstance(excinfo.value, SimscapeUnsupportedOperationError)


def test_zvcf_v2_refuses_without_a_loaded_model() -> None:
    q = np.zeros(3)
    with pytest.raises(ZvcfUnsupportedError):
        SimscapeAdapter().compute_zvcf_v2(q, q, q)


def test_legacy_zvcf_warns_and_delegates_to_the_rest_baseline(
    loaded: SimscapeAdapter,
) -> None:
    with (
        pytest.warns(DeprecationWarning, match="compute_zvbl"),
        pytest.raises(SimscapeUnsupportedOperationError, match="compute_zvbl"),
    ):
        loaded.compute_zvcf(_zeros(loaded))


def test_zvbl_is_deferred_to_matlab(loaded: SimscapeAdapter) -> None:
    with pytest.raises(SimscapeUnsupportedOperationError, match="compute_zvbl"):
        loaded.compute_zvbl(_zeros(loaded))


def test_zvbl_requires_a_loaded_model() -> None:
    with pytest.raises(SimscapeStateError):
        SimscapeAdapter().compute_zvbl(np.zeros(3))


@pytest.mark.parametrize(
    "q",
    [
        np.zeros((2, 2)),
        np.array([np.nan]),
        np.array([True]),
        np.array([1j]),
        np.array(["0.0"]),
    ],
)
def test_zvbl_validates_q(loaded: SimscapeAdapter, q: np.ndarray) -> None:
    with pytest.raises(ZvcfContractError, match="q"):
        loaded.compute_zvbl(q)


def test_zvbl_rejects_a_q_of_the_wrong_length(loaded: SimscapeAdapter) -> None:
    with pytest.raises(ZvcfContractError, match="q expected"):
        loaded.compute_zvbl(np.zeros(loaded.dof + 1))
