"""Independent generator of the ADR-0062 P4 golden fixture (#16152).

* File: ``tests/fixtures/zvcf_v2/goldens/affine_counterfactuals_v1.json``
* Regenerate: ``python3 -m tests.unit.simulation_backends.zvcf_v2_golden --write``
* Check:      ``python3 -m tests.unit.simulation_backends.zvcf_v2_golden --check``
  (structure and strings exact, floats within ``RTOL``/``ATOL``, so LAPACK
  rounding noise across machines is not reported as staleness)

The D4 control sub-components have their own contract document,
``tests/fixtures/zvcf_v2/goldens/control_subcomponents_v1.json``, written by
``--control-write`` and checked by ``--control-check``.

The expected arrays are derived without the production primitive, the KKT
solve or ``W^+``. With ``N`` an orthonormal basis of ``null(J)`` from the SVD,
the constrained acceleration with ``J a = gamma`` and ``N^T (M a - f) = 0`` is

    a(f, gamma) = a_p + H (f - M a_p),   a_p = J^+ gamma,
    H = N (N^T M N)^-1 N^T                 (= M^-1 P_c of ADR-0062 D1),

so every identifier is evaluated directly from its definition:
``ztcf/1 = a(f_0(q, v), -(Jdot v + beta))``, ``zvcf/2 = H B tau``,
``zvbl/1 = a(f_0(q, 0), -beta(q, 0))``, ``zvcp/1 = a(f_0(q, 0) + B tau,
-beta(q, 0))`` and ``full = a(f_0 + B tau, -(Jdot v + beta))``. Each D3
sub-component is the response to its own term alone.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "upstreamdrift.zvcf_v2.golden/1"
GOLDEN_PATH = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "zvcf_v2"
    / "goldens"
    / "affine_counterfactuals_v1.json"
)
RTOL = 1e-11  # P1 contract tolerance (ADR-0062); never widened
ATOL = 1e-12
IDENTIFIERS = {"ztcf": "ztcf/1", "zvcf": "zvcf/2", "zvbl": "zvbl/1", "zvcp": "zvcp/1"}
_FORCE_SIGNS = {"gravity": -1.0, "coriolis": -1.0, "elastic": -1.0}
_FORCE_SIGNS |= {"damping": -1.0, "preload": 1.0}


def _rigid_pendulum() -> dict[str, Any]:
    m, length, g, c, theta, omega = 1.3, 0.9, 9.81, 0.4, 0.7, -2.1
    plant = {
        "mass": [[m * length**2]],
        "actuation": [[1.0]],
        "gravity": [m * g * length * np.sin(theta)],
        "damping": [c * omega],
    }
    return {"plant": plant, "tau": [3.5]}


def _flexible_shaft_preload() -> dict[str, Any]:
    i1, i2, k, p, d, delta, delta_dot = 0.8, 0.15, 40.0, 2.5, 0.3, 0.05, 1.2
    plant = {
        "mass": [[i1 + i2, i2], [i2, i2]],
        "actuation": [[1.0], [0.0]],
        "elastic": [0.0, k * delta],
        "damping": [0.0, d * delta_dot],
        "preload": [0.0, p],
    }
    return {"plant": plant, "tau": [6.0]}


def _four_bar_plant(redundant: bool) -> dict[str, Any]:
    """Absolute link angles, unequal inertias, ``Jdot v != 0``, Baumgarte 7."""
    q, v = np.array([0.6, 0.35, 1.9]), np.array([1.3, -0.8, 0.5])
    lengths, ground, alpha = np.array([0.5, 1.1, -0.8]), 1.0, 7.0
    s, c = np.sin(q), np.cos(q)
    jac = np.vstack([-lengths * s, lengths * c])
    phi = np.array([lengths @ c - ground, lengths @ s])
    jdot_v = np.array([-(lengths * c) @ v**2, -(lengths * s) @ v**2])
    rows = [0, 1, 0] if redundant else [0, 1]  # repeated row: rank 2 of 3
    return {
        "mass": [[0.9, 0.12, 0.0], [0.12, 0.35, -0.05], [0.0, -0.05, 2.2]],
        "actuation": [[1.0, 0.0], [0.0, 1.0], [0.5, -1.0]] if redundant else np.eye(3),
        "gravity": np.array([4.1, -1.3, 2.7]) * c,
        "coriolis": np.array([0.11, -0.07, 0.04]) * v**2,
        "constraint_jacobian": jac[rows],
        "constraint_curvature": jdot_v[rows],
        "baumgarte": (2.0 * alpha * (jac @ v) + alpha**2 * phi)[rows],
        "baumgarte_static": (alpha**2 * phi)[rows],
    }


def _four_bar() -> dict[str, Any]:
    return {"plant": _four_bar_plant(False), "tau": [1.7, -0.6, 2.4]}


def _redundant_closure() -> dict[str, Any]:
    return {"plant": _four_bar_plant(True), "tau": [0.9, -2.2]}


CASE_BUILDERS: dict[str, Callable[[], dict[str, Any]]] = {
    "rigid_pendulum": _rigid_pendulum,
    "flexible_shaft_preload": _flexible_shaft_preload,
    "four_bar_unequal_inertia": _four_bar,
    "four_bar_redundant_closure": _redundant_closure,
}

CONTROL_SCHEMA = "upstreamdrift.zvcf_v2.control_golden/1"
CONTROL_GOLDEN_PATH = GOLDEN_PATH.parent / "control_subcomponents_v1.json"
CONTROL_METRICS = ("M", "I")  # ADR-0062 D4 metric labels, in production order
_CASE_CONTROLS: dict[str, dict[str, Any]] = {
    "rigid_pendulum": {"groups": {"drive": [0]}, "task_jacobian": [[1.0]]},
    "flexible_shaft_preload": {"groups": {"drive": [0]}, "task_jacobian": [[1.0, 0.5]]},
    "four_bar_unequal_inertia": {
        "groups": {"proximal": [0, 2], "distal": [1]},
        "task_jacobian": [[1.0, 0.0, 0.5], [0.0, 1.0, -0.25]],
    },
    "four_bar_redundant_closure": {
        "groups": {"proximal": [0], "distal": [1]},
        "task_jacobian": [[1.0, 0.0, 0.5], [0.0, 1.0, -0.25]],
    },
}


class _Tangent:
    """``a(f, gamma)`` on ``null(J)`` coordinates; ``J`` may be rank deficient."""

    def __init__(self, mass: np.ndarray, jac: np.ndarray) -> None:
        n = mass.shape[0]
        if jac.shape[0] == 0:
            basis, self._pinv = np.eye(n), np.zeros((n, 0))
        else:
            _, sing, vt = np.linalg.svd(jac)
            rank = int(np.sum(sing > max(jac.shape) * np.finfo(float).eps * sing[0]))
            basis, self._pinv = vt[rank:].T, np.linalg.pinv(jac)
        self.mass = mass
        self.h_op = basis @ np.linalg.solve(basis.T @ mass @ basis, basis.T)

    def accel(self, force: np.ndarray, gamma: np.ndarray) -> np.ndarray:
        particular = self._pinv @ gamma
        return particular + self.h_op @ (force - self.mass @ particular)


def _expected(inputs: dict[str, Any]) -> dict[str, Any]:
    plant = {
        key: np.asarray(value, dtype=float) for key, value in inputs["plant"].items()
    }
    tau = np.asarray(inputs["tau"], dtype=float)
    mass, act = plant["mass"], plant["actuation"]
    n = mass.shape[0]
    jac = plant.get("constraint_jacobian", np.zeros((0, n)))
    zero_n, zero_m = np.zeros(n), np.zeros(jac.shape[0])
    term = {name: plant.get(name, zero_n) for name in _FORCE_SIGNS}
    closure = {
        name: plant.get(name, zero_m)
        for name in ("constraint_curvature", "baumgarte", "baumgarte_static")
    }
    tangent = _Tangent(mass, jac)
    f_0 = np.sum([sign * term[name] for name, sign in _FORCE_SIGNS.items()], axis=0)
    f_static = term["preload"] - term["gravity"] - term["elastic"]
    gamma = -(closure["constraint_curvature"] + closure["baumgarte"])
    gamma_static = -closure["baumgarte_static"]
    drift = {
        name: tangent.accel(sign * term[name], zero_m)
        for name, sign in _FORCE_SIGNS.items()
    }
    drift["baumgarte"] = tangent.accel(zero_n, -closure["baumgarte"])
    drift["constraint_curvature"] = tangent.accel(
        zero_n, -closure["constraint_curvature"]
    )
    arrays = {
        "ztcf": tangent.accel(f_0, gamma),
        "zvcf": tangent.h_op @ act @ tau,
        "zvbl": tangent.accel(f_static, gamma_static),
        "zvcp": tangent.accel(f_static + act @ tau, gamma_static),
        "full": tangent.accel(f_0 + act @ tau, gamma),
        "per_actuator": (tangent.h_op @ act) * tau,
    }
    out: dict[str, Any] = {key: value.tolist() for key, value in arrays.items()}
    out["drift"] = {key: value.tolist() for key, value in drift.items()}
    return out


def _listify(value: Any) -> Any:
    return np.asarray(value, dtype=float).tolist()


def build_payload() -> dict[str, Any]:
    """The full golden document, regenerated from the case builders."""
    cases = []
    for name, builder in CASE_BUILDERS.items():
        raw = builder()
        plant = {key: _listify(value) for key, value in raw["plant"].items()}
        inputs = {"plant": plant, "tau": _listify(raw["tau"])}
        cases.append({"name": name, "inputs": inputs, "expected": _expected(inputs)})
    return {
        "schema": SCHEMA,
        "adr": "ADR-0062",
        "issue": "#16152 P4",
        "generator": "tests.unit.simulation_backends.zvcf_v2_golden",
        "method": "tangent-space minimal coordinates: H = N (N^T M N)^-1 N^T",
        "identifiers": IDENTIFIERS,
        "units": "SI; accelerations in rad/s^2 or m/s^2 per coordinate",
        "cases": cases,
    }


def _control_expected(inputs: dict[str, Any]) -> dict[str, Any]:
    """D4 splits from the definition, never from ``zvcf_v2``'s implementation."""
    plant = {
        key: np.asarray(value, dtype=float) for key, value in inputs["plant"].items()
    }
    tau = np.asarray(inputs["tau"], dtype=float)
    mass, act = plant["mass"], plant["actuation"]
    n = mass.shape[0]
    jac = plant.get("constraint_jacobian", np.zeros((0, n)))
    columns = (_Tangent(mass, jac).h_op @ act) * tau
    partition = {
        name: columns[:, indices].sum(axis=1)
        for name, indices in inputs["groups"].items()
    }
    task_jacobian = np.asarray(inputs["task_jacobian"], dtype=float)
    zvcf = columns.sum(axis=1)
    splits = {}
    for metric in CONTROL_METRICS:
        metric_operator = mass if metric == "M" else np.eye(n)
        inverse_metric_jt = np.linalg.solve(metric_operator, task_jacobian.T)
        projector = (
            inverse_metric_jt
            @ np.linalg.pinv(task_jacobian @ inverse_metric_jt)
            @ task_jacobian
        )
        task = projector @ zvcf
        splits[metric] = {
            "task": task.tolist(),
            "null_space": (zvcf - task).tolist(),
            "projector": projector.tolist(),
        }
    return {
        "per_actuator": columns.tolist(),
        "partition": {name: value.tolist() for name, value in partition.items()},
        "task_split": splits,
    }


def build_control_payload() -> dict[str, Any]:
    """The D4 control-sub-component golden, regenerated from the case builders."""
    cases = []
    for name, builder in CASE_BUILDERS.items():
        raw = builder()
        control = _CASE_CONTROLS[name]
        inputs = {
            "plant": {key: _listify(value) for key, value in raw["plant"].items()},
            "tau": _listify(raw["tau"]),
            "groups": control["groups"],
            "task_jacobian": _listify(control["task_jacobian"]),
        }
        cases.append(
            {"name": name, "inputs": inputs, "expected": _control_expected(inputs)}
        )
    return {
        "schema": CONTROL_SCHEMA,
        "adr": "ADR-0062",
        "issue": "#16152 P4",
        "generator": "tests.unit.simulation_backends.zvcf_v2_golden",
        "method": (
            "tangent-space H = N (N^T M N)^-1 N^T; "
            "N_G = G^-1 J_t^T (J_t G^-1 J_t^T)^+ J_t"
        ),
        "source_golden": GOLDEN_PATH.name,
        "identifiers": {
            "partition": IDENTIFIERS["zvcf"],
            "task_split": IDENTIFIERS["zvcf"],
        },
        "metrics": list(CONTROL_METRICS),
        "units": "SI; accelerations in rad/s^2 or m/s^2 per coordinate",
        "cases": cases,
    }


def _dump(value: Any, indent: int = 0) -> str:
    """Indented JSON for objects; every list stays on one line."""
    if not isinstance(value, dict):
        return json.dumps(value)
    pad = " " * (indent + 2)
    items = [f"{pad}{json.dumps(k)}: {_dump(v, indent + 2)}" for k, v in value.items()]
    return "{\n" + ",\n".join(items) + "\n" + " " * indent + "}"


def _render(payload: dict[str, Any]) -> str:
    payload = dict(payload)
    cases = payload.pop("cases")
    body = _dump(payload)[:-2]
    rendered = ",\n".join("    " + _dump(case, 4) for case in cases)
    return f'{body},\n  "cases": [\n{rendered}\n  ]\n}}\n'


def _document() -> str:
    return _render(build_payload())


def _float_close(stored: float, fresh: float) -> bool:
    return abs(stored - fresh) <= ATOL + RTOL * abs(fresh)


def stale_paths(stored: Any, fresh: Any, path: str = "") -> list[str]:
    """Paths where ``stored`` differs from ``fresh`` beyond rounding noise.

    Structure (keys, list lengths), strings, booleans and value types must
    match exactly; floats match within ``RTOL``/``ATOL``, the same rule as
    ``np.testing.assert_allclose`` in the freshness test. Empty means fresh.
    """
    if isinstance(fresh, dict) and isinstance(stored, dict):
        if stored.keys() != fresh.keys():
            return [path or "<root>"]
        return [
            bad
            for key in fresh
            for bad in stale_paths(stored[key], fresh[key], f"{path}.{key}".lstrip("."))
        ]
    if isinstance(fresh, list) and isinstance(stored, list):
        if len(stored) != len(fresh):
            return [path]
        return [
            bad
            for index, (old, new) in enumerate(zip(stored, fresh, strict=True))
            for bad in stale_paths(old, new, f"{path}[{index}]")
        ]
    numeric = (int, float)
    if (
        isinstance(fresh, numeric)
        and isinstance(stored, numeric)
        and not isinstance(fresh, bool)
        and not isinstance(stored, bool)
    ):
        return [] if _float_close(float(stored), float(fresh)) else [path]
    return [] if type(stored) is type(fresh) and stored == fresh else [path]


def main(argv: list[str] | None = None) -> int:
    """``--write``/``--control-write`` regenerate; ``--check``/``--control-check`` verify."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--control-write", action="store_true")
    parser.add_argument("--control-check", action="store_true")
    args = parser.parse_args(argv)
    if args.control_write or args.control_check:
        if args.control_write:
            CONTROL_GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
            CONTROL_GOLDEN_PATH.write_text(
                _render(build_control_payload()), encoding="utf-8"
            )
            return 0
        stored = json.loads(CONTROL_GOLDEN_PATH.read_text(encoding="utf-8"))
        return 1 if stale_paths(stored, build_control_payload()) else 0
    if args.write:
        GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN_PATH.write_text(_document(), encoding="utf-8")
        return 0
    stored = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    return 1 if stale_paths(stored, build_payload()) else 0


if __name__ == "__main__":
    sys.exit(main())
