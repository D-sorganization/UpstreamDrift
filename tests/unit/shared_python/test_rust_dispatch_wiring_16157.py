"""Regression tests for #16157 — three verified dead Rust dispatch seams.

Seams 1 (fsp_integration) and 3 (inverse_dyn_pinocchio) were fixed by wiring
the dispatch onto the surface the crates actually register; seam 2
(muscle_equilibrium) was resolved by deleting the dead branch (the Python
Newton root beats the crate's 1e-6 * F_max secant stop criterion).

Each seam runs against a throwaway copy of its module loaded while the native
crate resolves to a recording stub (in-place reloads would rebind dataclass
identities for other files on the same worker; stub pattern follows
tests/unit/physics/test_rust_kernel_version_guard.py).  Wired seams fail on
silent fallback, the removed seam fails if the backend is consulted again,
crate-source anchors pin names to the real #[pymodule] registrations, and
wheel-gated tests observe genuine native execution where wheels exist.
"""

from __future__ import annotations

import importlib.util
import logging
import math
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
PHYSICS_LIB = REPO_ROOT / "rust_core/upstream-physics/src/lib.rs"
MUSCLE_EQ_RS = REPO_ROOT / "rust_core/upstream-muscle/src/muscle_equilibrium.rs"
MUSCLE_EQ_PY = REPO_ROOT / "src/shared/python/biomechanics/muscle_equilibrium.py"
PINOCCHIO_BINDINGS = REPO_ROOT / "rust_core/upstream-pinocchio-id/src/bindings.rs"
FSP_NAMES = (
    "calculate_fsp",
    "fsp_slope_deg",
    "fsp_direction_deg",
    "point_to_fsp_distance",
)


def _stub(name: str, **attrs: object) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    return mod


def _probe_load(monkeypatch, real_module, probe, wheel=None, stub=None):
    """Throwaway copy of real_module; its wheel import resolves to the stub.

    Loading under a private sibling name (instead of reloading) keeps the
    pristine module's dataclass identities stable for other test files.
    """
    qualified = f"{real_module.__package__}.{probe}"
    spec = importlib.util.spec_from_file_location(qualified, Path(real_module.__file__))
    assert spec is not None and spec.loader is not None
    if stub is not None:
        monkeypatch.setitem(sys.modules, wheel, stub)
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(qualified, None)
    return module


# ── Seam 1 — biomechanics.fsp_integration (defect 1, FIXED) ─────────────────


def _fsp_stub(calls: list) -> types.ModuleType:
    class _StubPlane:
        normal = [0.0, 0.0, 1.0]
        centroid = [0.0, 0.0, 0.0]

    probe_answers = [30.0]  # the import-time known-answer probe (#18447)

    def _recorder(name, value):
        def fn(*args):
            if name == "fsp_direction_deg" and probe_answers:
                return probe_answers.pop()
            calls.append(name)
            return value

        return fn

    return _stub(
        "upstream_physics",
        Plane=_StubPlane,
        calculate_fsp=_recorder("calculate_fsp", _StubPlane()),
        fsp_slope_deg=_recorder("fsp_slope_deg", 11.0),
        fsp_direction_deg=_recorder("fsp_direction_deg", 22.0),
        point_to_fsp_distance=_recorder("point_to_fsp_distance", 0.25),
    )


def test_fsp_dispatch_reaches_native_functions(monkeypatch):
    from src.shared.python.biomechanics import fsp_integration

    calls: list = []
    mod = _probe_load(
        monkeypatch, fsp_integration, "_p1", "upstream_physics", _fsp_stub(calls)
    )
    frames = [
        {
            "clubhead": np.array([float(i), 0.5 * np.sin(0.1 * i), float(i) * 0.1]),
            "clubhead_velocity": np.array([0.0, 0.0, float(40 - abs(20 - i))]),
            "lead_hand": np.array([float(i) * 0.5, 0.0, float(i) * 0.05]),
        }
        for i in range(40)
    ]
    result = mod.compute_swing_fsp(frames)

    for fn in FSP_NAMES:
        assert fn in calls, f"{fn} silently fell back to the NumPy path"
    # Sentinel values are unreachable from the fallback: the public pipeline
    # genuinely consumed the native results.
    assert result.slope_deg == pytest.approx(11.0)
    assert result.direction_deg == pytest.approx(22.0)
    assert np.allclose(result.clubhead_deviations, 0.25)


def test_fsp_stale_wheel_surfaces_warning_and_falls_back(monkeypatch, caplog):
    """A wheel predating the FSP kernels must degrade loudly, not silently."""
    from src.shared.python.biomechanics import fsp_integration

    with caplog.at_level(logging.WARNING):
        mod = _probe_load(
            monkeypatch,
            fsp_integration,
            "_p2",
            "upstream_physics",
            _stub("upstream_physics"),
        )
        assert mod._RUST_AVAILABLE is False
        plane = mod._fit_plane(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]))
    assert plane.__class__.__name__ == "_NumpyPlane"
    warned = any(
        "FSP" in r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
    )
    assert warned, "stale upstream_physics wheel must warn, not fall back silently"


def test_fsp_collinear_guard_matches_the_crate():
    """Both dispatch paths reject collinear input with the same ValueError."""
    from src.shared.python.biomechanics import fsp_integration

    mod = _probe_load(monkeypatch=None, real_module=fsp_integration, probe="_p3")
    with pytest.raises(ValueError, match="collinear"):
        mod._fit_plane(np.array([[0.0, 0, 0], [1, 0, 0.1], [2, 0, 0.2]]))


def test_fsp_crate_surface_matches_the_seam():
    """Anchor: FSP fns are top-level on upstream_physics; no fsp submodule."""
    src = PHYSICS_LIB.read_text(encoding="utf-8")
    assert "add_submodule" not in src, (
        "crate gained a submodule; revisit the seam import"
    )
    flat = " ".join(src.split())
    for fn in FSP_NAMES:
        assert f"wrap_pyfunction!(fsp::python::{fn}" in flat or (
            f"wrap_pyfunction!( fsp::python::{fn}," in flat
        ), f"{fn} is not registered on the upstream_physics pymodule"


def _wheel_answers_fsp_direction(wheel) -> bool:
    """Known-answer check that never consults the seam's own flag or probe.

    A plane tilted off vertical whose strike line sits -50 degrees from a
    target line that is itself rotated 20 degrees from +X.
    """
    if not all(hasattr(wheel, name) for name in FSP_NAMES):
        return False
    strike, target = math.radians(-30.0), math.radians(20.0)
    along = [math.cos(strike), math.sin(strike), 0.0]
    up_slope = [-0.5 * math.sin(strike), 0.5 * math.cos(strike), 1.0]
    plane = wheel.calculate_fsp([[0.0, 0.0, 0.0], along, up_slope])
    try:
        answer = wheel.fsp_direction_deg(
            plane, [math.cos(target), math.sin(target), 0.0]
        )
    except TypeError:  # an older signature
        return False
    return math.isclose(answer, -50.0, rel_tol=1e-9)


@pytest.mark.skipif(
    importlib.util.find_spec("upstream_physics") is None,
    reason="upstream_physics wheel not installed on this interpreter",
)
def test_fsp_native_execution_observed_with_installed_wheel(caplog):
    """A current wheel MUST run natively; a stale one MUST warn and fall back.

    GitHub Actions builds the wheel from this tree, so stale is a failure there.
    """
    import upstream_physics

    from src.shared.python.biomechanics import fsp_integration

    with caplog.at_level(logging.WARNING):
        mod = _probe_load(monkeypatch=None, real_module=fsp_integration, probe="_p4")
    if not _wheel_answers_fsp_direction(upstream_physics):
        assert os.environ.get("GITHUB_ACTIONS") != "true", (
            "the wheel built in CI gives the wrong FSP direction"
        )
        assert mod._RUST_AVAILABLE is False
        assert "upstream_physics wheel is stale" in caplog.text
        plane = mod._fit_plane(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]))
        assert type(plane).__name__ == "_NumpyPlane"
        return
    assert mod._RUST_AVAILABLE is True, (
        "upstream_physics is installed but the seam reports the NumPy fallback"
    )
    pts = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    plane = mod._fit_plane(pts)
    assert type(plane).__name__ == "Plane"
    _, _, vt = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)
    assert np.allclose(np.abs(np.asarray(plane.normal, float)), np.abs(vt[-1]))


# ── Seam 2 — biomechanics.muscle_equilibrium (defect 2, REMOVED) ────────────
#
# Wiring the dead branch would route solves into upstream_muscle's secant
# solver (stop criterion 1e-6 * F_max), coarser than the 1e-9 residual
# contract mtu_joint_actuator consumers rely on — Python Newton was kept.


def _muscle_stub(calls: list) -> types.ModuleType:
    class _Recording:
        def __init__(self, *args):
            calls.append((type(self).__name__, args))

    class EquilibriumSolver(_Recording):
        def solve_fiber_length(self, *args):
            calls.append(("solve_fiber_length", args))
            return 0.111

        def solve_fiber_velocity(self, *args):
            calls.append(("solve_fiber_velocity", args))
            return 0.222

    def compute_equilibrium_state(*args):
        calls.append(("compute_equilibrium_state", args))
        return (0.333, 0.444)

    return _stub(
        "upstream_muscle",
        MuscleParameters=_Recording,
        HillMuscleModel=_Recording,
        EquilibriumSolver=EquilibriumSolver,
        compute_equilibrium_state=compute_equilibrium_state,
    )


@pytest.fixture()
def python_muscle():
    from src.shared.python.biomechanics.hill_muscle import (
        HillMuscleModel,
        MuscleParameters,
    )

    return HillMuscleModel(
        MuscleParameters(F_max=1000.0, l_opt=0.12, l_slack=0.25, v_max=1.2)
    )


def test_muscle_equilibrium_never_consults_native_backend(monkeypatch, python_muscle):
    """With an importable upstream_muscle the solver must still ignore it."""
    from src.shared.python.biomechanics import muscle_equilibrium

    calls: list = []
    mod = _probe_load(
        monkeypatch, muscle_equilibrium, "_p5", "upstream_muscle", _muscle_stub(calls)
    )
    solver = mod.EquilibriumSolver(python_muscle)
    assert not hasattr(solver, "_rust_backend"), (
        "dead Rust dispatch reintroduced (removal was the #16157 resolution)"
    )
    assert not hasattr(mod, "HAS_RUST_BACKEND"), (
        "stale native-capability flag reintroduced in muscle_equilibrium"
    )
    l_ce = solver.solve_fiber_length(0.37, 0.5)
    v_ce = solver.solve_fiber_velocity(0.37, 0.05, 0.5, l_ce)
    pair = mod.compute_equilibrium_state(python_muscle, 0.37, 0.05, 0.5)

    assert calls == [], "muscle_equilibrium dispatched to the native backend"
    assert abs(solver._equilibrium_residual(l_ce, 0.37, 0.5)) < 1e-9
    assert np.isfinite(v_ce)
    assert pair[0] == pytest.approx(l_ce, abs=1e-9)


def test_muscle_equilibrium_module_has_no_dead_backend_probe():
    """Anti-regression: no handle probing or crate imports remain in the seam."""
    src = MUSCLE_EQ_PY.read_text(encoding="utf-8")
    assert "import upstream_muscle" not in src
    assert "_rust_backend" not in src
    assert "HAS_RUST_BACKEND" not in src


def test_muscle_kernel_tolerance_justifies_the_python_path():
    """Anchor: the crate's secant stop criterion is coarser than 1e-9."""
    rs = MUSCLE_EQ_RS.read_text(encoding="utf-8")
    assert "let tolerance = 1e-6;" in rs, (
        "upstream-muscle secant tolerance changed; re-evaluate #16157's removal"
    )


# ── Seam 3 — motion_pipeline.matching.inverse_dyn_pinocchio (defect 3, FIXED)


def _pinocchio_id_stub(calls: list, boom: Exception | None = None):
    def inverse_dynamics(
        q, times, rnea_callback, qdot_override=None, qddot_override=None
    ):
        calls.append("inverse_dynamics")
        if boom is not None:
            raise boom
        fd = np.gradient(q, times, axis=0)
        qdot = np.asarray(qdot_override) if qdot_override is not None else fd
        qddot = np.asarray(qddot_override) if qddot_override is not None else fd
        tau = np.vstack(
            [rnea_callback(q[i], qdot[i], qddot[i]) for i in range(q.shape[0])]
        )
        return qdot, qddot, tau

    return _stub(
        "upstream_pinocchio_id",
        compute_qdot=lambda q, times: np.gradient(q, times, axis=0),
        compute_qddot=lambda q, times: np.gradient(q, times, axis=0),
        inverse_dynamics=inverse_dynamics,
    )


def _drive_native_case(monkeypatch, stub, probe, outer_loop="1"):
    from src.shared.python.motion_pipeline.matching import inverse_dyn_pinocchio

    mod = _probe_load(
        monkeypatch, inverse_dyn_pinocchio, probe, "upstream_pinocchio_id", stub
    )
    monkeypatch.setenv("RUST_OUTER_LOOP", outer_loop)
    times = np.arange(6, dtype=np.float64) * 0.01
    rng = np.random.default_rng(16157)
    q = rng.uniform(-1.0, 1.0, size=(6, 3))
    v = rng.uniform(-2.0, 2.0, size=(6, 3))
    a = rng.uniform(-9.0, 9.0, size=(6, 3))

    def rnea(model, data, qq, vv, aa):  # noqa: ARG001
        return np.asarray(aa, dtype=np.float64) + 0.1 * np.asarray(vv, dtype=np.float64)

    frames = mod.PinocchioInverseDynMatchingSolver._compute_torque_frames(
        model=None,
        data=None,
        pin=types.SimpleNamespace(rnea=rnea),
        times=times,
        q_all=q,
        qdot_all=v,
        qddot_all=a,
    )
    expected = np.array([rnea(None, None, q[i], v[i], a[i]) for i in range(len(times))])
    return frames, times, expected


def test_pinocchio_id_outer_loop_calls_native_inverse_dynamics(monkeypatch):
    calls: list = []
    frames, times, expected = _drive_native_case(
        monkeypatch, _pinocchio_id_stub(calls), "_p6"
    )
    assert calls.count("inverse_dynamics") == 1, (
        "the RUST_OUTER_LOOP branch never reached the native outer loop"
    )
    assert np.allclose(np.array([f.tau for f in frames]), expected)
    assert [f.timestamp for f in frames] == pytest.approx(list(times))


def test_pinocchio_id_native_failure_falls_back_with_warning(monkeypatch, caplog):
    stub = _pinocchio_id_stub([], boom=RuntimeError("simulated native failure"))
    with caplog.at_level(logging.WARNING):
        frames, _, expected = _drive_native_case(monkeypatch, stub, "_p7")
    assert np.allclose(np.array([f.tau for f in frames]), expected)
    assert any("outer loop failed" in r.getMessage() for r in caplog.records), (
        "a native outer-loop failure must be logged, not swallowed"
    )


def test_pinocchio_id_env_disable_uses_python_loop(monkeypatch):
    """RUST_OUTER_LOOP=0 must bypass the native driver entirely."""
    calls: list = []
    _drive_native_case(monkeypatch, _pinocchio_id_stub(calls), "_p8", outer_loop="0")
    assert calls == []


def test_pinocchio_id_crate_surface_matches_the_seam():
    """Anchor: bindings.rs registers exactly the entry points the seam calls."""
    src = PINOCCHIO_BINDINGS.read_text(encoding="utf-8")
    assert "fn upstream_pinocchio_id" in src
    for fn in ("compute_qdot", "compute_qddot", "inverse_dynamics"):
        assert f"wrap_pyfunction!({fn}, m)" in src, f"{fn} missing from the pymodule"
