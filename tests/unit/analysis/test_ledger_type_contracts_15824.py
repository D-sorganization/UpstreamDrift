"""Contract tests for the strict numeric ledger validators (#15824 slice 1).

These pin PRE-LEDGER-01/02 behaviour: booleans are rejected before any float
coercion, returned arrays are immutable float64 defensive copies, and a mass
matrix must be square, symmetric, Cholesky-positive-definite and well
conditioned.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.analysis.ledger_types import (
    MASS_CONDITION_MAX,
    MASS_SYMMETRY_TOL,
    validate_finite_float,
    validate_real_matrix,
    validate_real_vector,
    validate_spd_mass_matrix,
)
from src.shared.python.simulation_backends.zvcf_v2 import (
    ZvcfNonFiniteInputError,
    ZvcfNonSPDError,
    ZvcfShapeMismatchError,
)

pytestmark = pytest.mark.unit


def _spd(size: int = 3) -> np.ndarray:
    """Strictly diagonally dominant SPD matrix with exact float64 symmetry."""
    base = np.eye(size, dtype=np.float64) * 4.0
    for i in range(size - 1):
        base[i, i + 1] = 0.5
        base[i + 1, i] = 0.5
    return base


class TestFiniteFloat:
    def test_accepts_real_scalars(self) -> None:
        assert validate_finite_float(2.5, "x") == 2.5
        assert validate_finite_float(3, "x") == 3.0
        assert validate_finite_float(np.float64(-1.25), "x") == -1.25
        assert validate_finite_float(np.int64(7), "x") == 7.0

    @pytest.mark.parametrize("bad", [True, False, np.bool_(True)])
    def test_rejects_bool_before_coercion(self, bad: object) -> None:
        with pytest.raises(ZvcfNonFiniteInputError, match="finite real scalar"):
            validate_finite_float(bad, "x")

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_rejects_non_finite(self, bad: float) -> None:
        with pytest.raises(ZvcfNonFiniteInputError, match="must be finite"):
            validate_finite_float(bad, "x")

    @pytest.mark.parametrize("bad", [None, "1.0", 1 + 2j, [1.0]])
    def test_rejects_non_scalar_types(self, bad: object) -> None:
        with pytest.raises(ZvcfNonFiniteInputError):
            validate_finite_float(bad, "x")


class TestRealVector:
    def test_returns_float64_vector(self) -> None:
        out = validate_real_vector([1, 2, 3], "v")
        assert out.dtype == np.float64
        assert out.shape == (3,)
        assert out.tolist() == [1.0, 2.0, 3.0]

    def test_result_is_immutable(self) -> None:
        out = validate_real_vector([1.0, 2.0], "v")
        assert out.flags.writeable is False
        with pytest.raises(ValueError, match="read-only"):
            out[0] = 9.0

    def test_defensive_copy_sheds_input_aliasing(self) -> None:
        source = np.array([1.0, 2.0])
        out = validate_real_vector(source, "v")
        source[0] = 99.0
        assert out[0] == 1.0
        assert out.flags.writeable is False

    def test_rejects_bool_element_before_coercion(self) -> None:
        with pytest.raises(ZvcfNonFiniteInputError, match="finite real 1-D"):
            validate_real_vector([1.0, True], "v")

    def test_rejects_bool_dtype_array(self) -> None:
        with pytest.raises(ZvcfNonFiniteInputError, match="finite real 1-D"):
            validate_real_vector(np.array([True, False]), "v")

    @pytest.mark.parametrize("bad", [[], np.zeros((2, 2)), np.zeros(3).reshape(1, 3)])
    def test_rejects_empty_and_non_1d(self, bad: object) -> None:
        with pytest.raises(ZvcfShapeMismatchError):
            validate_real_vector(bad, "v")

    def test_enforces_declared_size(self) -> None:
        with pytest.raises(ZvcfShapeMismatchError, match=r"expected \(4,\)"):
            validate_real_vector([1.0, 2.0, 3.0], "v", size=4)
        assert validate_real_vector([1.0, 2.0, 3.0], "v", size=3).size == 3

    def test_rejects_non_finite(self) -> None:
        with pytest.raises(ZvcfNonFiniteInputError):
            validate_real_vector([1.0, float("nan")], "v")

    def test_rejects_none(self) -> None:
        with pytest.raises(ZvcfNonFiniteInputError, match="finite real 1-D"):
            validate_real_vector(None, "v")


class TestRealMatrix:
    def test_returns_readonly_float64_matrix(self) -> None:
        out = validate_real_matrix([[1, 2], [3, 4]], "M")
        assert out.dtype == np.float64
        assert out.flags.writeable is False
        assert out.tolist() == [[1.0, 2.0], [3.0, 4.0]]

    def test_rejects_1d_input(self) -> None:
        with pytest.raises(ZvcfShapeMismatchError, match="must be a 2-D matrix"):
            validate_real_matrix([1.0, 2.0], "M")

    def test_rejects_empty_rows_by_default(self) -> None:
        with pytest.raises(ZvcfShapeMismatchError, match="must be non-empty"):
            validate_real_matrix(np.zeros((0, 3)), "M")

    def test_allows_empty_rows_on_request(self) -> None:
        out = validate_real_matrix(np.zeros((0, 3)), "M", allow_empty_rows=True)
        assert out.shape == (0, 3)

    def test_enforces_declared_shape(self) -> None:
        with pytest.raises(ZvcfShapeMismatchError, match=r"expected \(2, 3\)"):
            validate_real_matrix(np.ones((2, 2)), "M", (2, 3))
        assert validate_real_matrix(np.ones((2, 3)), "M", (2, 3)).shape == (2, 3)

    def test_rejects_bool_element_before_coercion(self) -> None:
        with pytest.raises(ZvcfNonFiniteInputError, match="finite real 2-D"):
            validate_real_matrix([[1.0, True], [2.0, 3.0]], "M")

    def test_ragged_input_is_rejected_not_coerced(self) -> None:
        with pytest.raises(ZvcfNonFiniteInputError):
            validate_real_matrix([[1.0], [2.0, 3.0]], "M")


class TestSpdMassMatrix:
    def test_accepts_spd_matrix(self) -> None:
        out = validate_spd_mass_matrix(_spd())
        assert out.shape == (3, 3)
        assert out.dtype == np.float64
        assert out.flags.writeable is False

    def test_rejects_non_square(self) -> None:
        with pytest.raises(ZvcfShapeMismatchError, match="must be square"):
            validate_spd_mass_matrix(np.ones((2, 3)))

    def test_rejects_asymmetry_beyond_tolerance(self) -> None:
        assert MASS_SYMMETRY_TOL < 0.5
        with pytest.raises(ZvcfNonSPDError, match="symmetry residual"):
            validate_spd_mass_matrix(np.array([[1.0, 2.0], [0.0, 1.0]]))

    def test_tolerates_asymmetry_within_budget(self) -> None:
        mat = _spd(2)
        mat[0, 1] += MASS_SYMMETRY_TOL * 0.25
        assert validate_spd_mass_matrix(mat).shape == (2, 2)

    def test_rejects_indefinite(self) -> None:
        with pytest.raises(ZvcfNonSPDError, match="positive definite"):
            validate_spd_mass_matrix(np.array([[1.0, 2.0], [2.0, 1.0]]))

    def test_rejects_condition_number_above_budget(self) -> None:
        assert MASS_CONDITION_MAX < 1e13
        ill = np.diag([MASS_CONDITION_MAX * 10.0, 1.0])
        with pytest.raises(ZvcfNonSPDError, match="condition number"):
            validate_spd_mass_matrix(ill)

    def test_accepts_condition_at_budget(self) -> None:
        assert validate_spd_mass_matrix(np.eye(2)).shape == (2, 2)

    def test_rejects_non_finite(self) -> None:
        with pytest.raises(ZvcfNonFiniteInputError):
            validate_spd_mass_matrix(np.array([[float("inf"), 0.0], [0.0, 1.0]]))

    def test_rejects_bool_element(self) -> None:
        with pytest.raises(ZvcfNonFiniteInputError, match="finite real 2-D"):
            validate_spd_mass_matrix([[1.0, True], [0.0, 1.0]])
