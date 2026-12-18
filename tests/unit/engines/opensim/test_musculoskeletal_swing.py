"""Unit tests for the musculoskeletal swing helpers (issue #11617)."""

from __future__ import annotations

import inspect
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from src.engines.physics_engines.opensim.python import musculoskeletal_swing as ms
from src.engines.physics_engines.opensim.python.musculoskeletal_grf import (
    DEFAULT_CONTACT_HEIGHT_TOL_M,
    DEFAULT_FRICTION,
    DEFAULT_RIDGE,
    DEFAULT_TEMPORAL_WEIGHT,
    DEFAULT_WRENCH_EQUALITY_SCALE,
    MAX_RIDGE_TO_EQUALITY_RATIO,
    MAX_TEMPORAL_TO_EQUALITY_RATIO,
    GroundReactionSettings,
    TemporalWrenchConfig,
    default_contact_points,
    friction_generators,
    solve_contact_forces,
)
from src.engines.physics_engines.opensim.python.musculoskeletal_solvers import (
    SolveWindow,
    summarize_solution,
)
from src.shared.python.contracts import (
    ContractLevel,
    PreconditionError,
    get_contract_level,
    set_contract_level,
)
from tests.helpers.opensim_support import require_opensim

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
ARCHITECTURE_BUDGET = REPO_ROOT / "scripts" / "config" / "architecture_budget.json"


@pytest.fixture(autouse=True)
def _enforce_contracts() -> Iterator[None]:
    """Pin DbC enforcement so precondition tests also hold under ``python -O``.

    ``require`` is switched off when the contract level resolves to OFF, which is
    the default under ``-O``; the tests check the contracts, not that default.
    """
    previous = get_contract_level()
    set_contract_level(ContractLevel.ENFORCE)
    yield
    set_contract_level(previous)


def test_muscle_group_and_side() -> None:
    assert ms.muscle_group("glmax2_r") == "hip extensors"
    assert ms.muscle_group("recfem_l") == "quadriceps"
    assert ms.muscle_group("gaslat_r") == "plantarflexors"
    assert ms.muscle_group("mystery_r") == "other"
    assert ms.muscle_side("soleus_l") == "l"
    assert ms.muscle_side("lumbar") == "?"
    with pytest.raises(ValueError):
        ms.muscle_group("")


def test_map_coordinates_state_paths_and_unmapped() -> None:
    labels = [
        "/jointset/hip_r/hip_flexion_r/value",
        "/jointset/hip_r/hip_flexion_r/speed",
        "/jointset/foo/bar/value",
    ]
    mapping = ms.map_coordinates(labels, ["hip_flexion_r", "knee_angle_r"])
    assert mapping.mapped == {"hip_flexion_r": labels[0]}
    assert mapping.unmapped_model == ("knee_angle_r",)
    assert mapping.unmapped_source == (labels[2],)
    assert mapping.coverage(["hip_flexion_r", "knee_angle_r"]) == pytest.approx(0.5)


def test_map_coordinates_rejects_duplicates() -> None:
    with pytest.raises(ms.MappingError):
        ms.map_coordinates(["a/x/value", "b/x/value"], ["x"])


def test_sto_round_trip(tmp_path: Path) -> None:
    t = np.linspace(0.0, 1.0, 20)
    cols = {"a": np.sin(t), "b": t**2}
    path = ms.write_sto(tmp_path / "k.sto", t, cols)
    t2, back = ms.read_states_table(path)
    np.testing.assert_allclose(t2, t, atol=1e-8)
    np.testing.assert_allclose(back["a"], cols["a"], atol=1e-8)
    with pytest.raises(FileNotFoundError):
        ms.read_states_table(tmp_path / "missing.sto")
    with pytest.raises(ValueError):
        ms.write_sto(tmp_path / "bad.sto", t, {"a": t[:-1]})


def test_smooth_kinematics_removes_noise_keeps_signal() -> None:
    t = np.arange(0, 2.0, 1.0 / 360.0)
    clean = np.sin(2 * np.pi * 1.0 * t)
    noisy = clean + 0.05 * np.sin(2 * np.pi * 90.0 * t)
    out = ms.smooth_kinematics(t, {"q": noisy}, 15.0)["q"]
    assert np.max(np.abs(out[30:-30] - clean[30:-30])) < 0.01
    with pytest.raises(ValueError):
        ms.smooth_kinematics(t, {"q": noisy}, 500.0)
    with pytest.raises(ValueError):
        ms.smooth_kinematics(t**2 + t, {"q": noisy}, 15.0)


def test_resolve_base_model_reports_probed_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ms, "REPO_ROOT", tmp_path)
    monkeypatch.delenv(ms.BASE_MODEL_ENV, raising=False)
    with pytest.raises(FileNotFoundError, match="Probed"):
        ms.resolve_base_model()
    fake = tmp_path / "m.osim"
    fake.write_text("<x/>")
    assert ms.resolve_base_model(fake) == fake


def _vertical_jacobian() -> np.ndarray:
    """One point whose position is the three root translations (identity)."""
    jac = np.zeros((1, 3, 6))
    jac[0, :, 3:] = np.eye(3)
    return jac


def test_contact_force_supports_weight() -> None:
    required = np.array([0.0, 0.0, 0.0, 0.0, 800.0, 0.0])
    forces, spin, resid = solve_contact_forces(
        required, _vertical_jacobian(), np.array([True])
    )
    assert resid < 1.0
    assert forces[0, 1] == pytest.approx(800.0, rel=1e-2)
    assert abs(forces[0, 0]) < 5.0 and spin[0] == 0.0


def test_contact_force_friction_limit_leaves_residual() -> None:
    required = np.array([0.0, 0.0, 0.0, 800.0, 100.0, 0.0])  # needs mu = 8
    forces, _, resid = solve_contact_forces(
        required, _vertical_jacobian(), np.array([True]), mu=0.5
    )
    assert resid > 100.0
    assert np.all(forces[:, 1] >= 0.0)


def test_contact_force_inactive_points_carry_nothing() -> None:
    required = np.array([0.0, 0.0, 0.0, 0.0, 50.0, 0.0])
    forces, _, resid = solve_contact_forces(
        required, _vertical_jacobian(), np.array([False])
    )
    assert not forces.any()
    assert resid == pytest.approx(50.0)


def test_contact_force_validates_shapes() -> None:
    with pytest.raises(ValueError):
        solve_contact_forces(np.zeros(5), _vertical_jacobian(), np.array([True]))
    with pytest.raises(ValueError):
        friction_generators(0.0)


def test_solve_contact_forces_temporal_regularization_preserves_exact_net_wrench() -> (
    None
):
    jac = np.zeros((2, 3, 6))
    jac[0, :, 3:] = np.eye(3)
    jac[1, :, 3:] = np.eye(3)
    required = np.array([0.0, 0.0, 0.0, 0.0, 800.0, 0.0])
    prev_forces = np.array([[0.0, 500.0, 0.0], [0.0, 300.0, 0.0]])

    forces, _, resid = solve_contact_forces(
        required,
        jac,
        np.array([True, True]),
        temporal=TemporalWrenchConfig(prev_forces=prev_forces, temporal_weight=10.0),
    )
    assert resid < 1e-6
    assert np.linalg.norm(forces - prev_forces) < 5.0
    assert forces[:, 1].sum() == pytest.approx(800.0, abs=1e-6)


def test_solve_contact_forces_validates_temporal_preconditions() -> None:
    required = np.array([0.0, 0.0, 0.0, 0.0, 800.0, 0.0])
    jac = _vertical_jacobian()
    active = np.array([True])
    with pytest.raises(ValueError, match="temporal_weight"):
        TemporalWrenchConfig(temporal_weight=-1.0)
    with pytest.raises(ValueError, match="wrench_equality_scale"):
        TemporalWrenchConfig(wrench_equality_scale=0.0)
    with pytest.raises(ValueError, match="prev_forces"):
        solve_contact_forces(
            required,
            jac,
            active,
            temporal=TemporalWrenchConfig(prev_forces=np.zeros((2, 3))),
        )
    with pytest.raises(ValueError, match="prev_forces"):
        solve_contact_forces(
            required,
            jac,
            active,
            temporal=TemporalWrenchConfig(prev_forces=np.array([[0.0, np.nan, 0.0]])),
        )


def test_temporal_wrench_config_stores_readonly_copy_of_prev_forces() -> None:
    src = np.array([[1.0, 2.0, 3.0]])
    cfg = TemporalWrenchConfig(prev_forces=src, temporal_weight=1e-2)
    src[0, 1] = 999.0
    assert cfg.prev_forces is not None
    assert cfg.prev_forces[0, 1] == pytest.approx(2.0)
    assert cfg.prev_forces.flags.writeable is False


def _lever_frame() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two points on a ±0.1 m lever: exact split of ``sum F_y = 800`` is 650/150 N."""
    jac = np.zeros((2, 3, 6))
    jac[:, 1, 4] = 1.0
    jac[0, 1, 3] = 0.1
    jac[1, 1, 3] = -0.1
    required = np.array([0.0, 0.0, 0.0, 50.0, 800.0, 0.0])
    prev_forces = np.array([[0.0, 300.0, 0.0], [0.0, 300.0, 0.0]])
    return jac, required, prev_forces


def test_max_temporal_weight_preserves_net_wrench() -> None:
    """At the largest accepted temporal weight the exact net wrench is kept."""
    scale = DEFAULT_WRENCH_EQUALITY_SCALE
    jac, required, prev_forces = _lever_frame()
    forces, _, resid = solve_contact_forces(
        required,
        jac,
        np.array([True, True]),
        temporal=TemporalWrenchConfig(
            prev_forces=prev_forces,
            temporal_weight=MAX_TEMPORAL_TO_EQUALITY_RATIO * scale**2,
            wrench_equality_scale=scale,
        ),
    )
    assert resid < 1e-2
    assert forces[0, 1] == pytest.approx(650.0, abs=0.05)
    assert forces[1, 1] == pytest.approx(150.0, abs=0.05)


def test_regularization_that_would_degrade_net_wrench_is_refused() -> None:
    """The largest accepted ridge may not pull the wrench away from the exact split."""
    scale = DEFAULT_WRENCH_EQUALITY_SCALE
    jac, required, prev_forces = _lever_frame()
    with pytest.raises(PreconditionError, match="net-wrench"):
        solve_contact_forces(
            required,
            jac,
            np.array([True, True]),
            ridge=MAX_RIDGE_TO_EQUALITY_RATIO * scale**2,
            temporal=TemporalWrenchConfig(prev_forces=prev_forces),
        )


def test_large_temporal_weight_cannot_degrade_net_wrench() -> None:
    """Large temporal_weight relative to wrench_equality_scale**2 is refused."""
    with pytest.raises(PreconditionError, match="temporal_weight"):
        TemporalWrenchConfig(temporal_weight=1e8, wrench_equality_scale=1e4)
    with pytest.raises(PreconditionError, match="temporal_weight"):
        GroundReactionSettings(temporal_weight=1e4, wrench_equality_scale=1e4)
    with pytest.raises(PreconditionError, match="ridge"):
        solve_contact_forces(
            np.array([0.0, 0.0, 0.0, 0.0, 800.0, 0.0]),
            _vertical_jacobian(),
            np.array([True]),
            ridge=1e6,
            temporal=TemporalWrenchConfig(wrench_equality_scale=1.0),
        )


@pytest.mark.parametrize(
    "bad_prev",
    [
        [[True, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[np.True_, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [np.array([True, False, False]), np.zeros(3)],
        np.ones((2, 3), dtype=bool),
        np.array([["1.0", "0.0", "0.0"]]),
        np.zeros((2, 2)),
        np.zeros((2,)),
        np.array([[0.0, np.nan, 0.0]]),
        np.array([[0.0, np.inf, 0.0]]),
    ],
)
def test_temporal_config_rejects_bad_prev_forces_in_post_init(bad_prev: Any) -> None:
    with pytest.raises(PreconditionError, match="prev_forces"):
        TemporalWrenchConfig(prev_forces=bad_prev)


def test_solve_contact_forces_rejects_non_config_temporal() -> None:
    with pytest.raises(TypeError, match="TemporalWrenchConfig"):
        solve_contact_forces(
            np.array([0.0, 0.0, 0.0, 0.0, 800.0, 0.0]),
            _vertical_jacobian(),
            np.array([True]),
            temporal={"temporal_weight": 1.0},  # type: ignore[arg-type]
        )


def test_new_preconditions_still_raise_when_contracts_are_off() -> None:
    """All new validation must hold under python -O / ContractLevel.OFF."""
    import src.engines.physics_engines.opensim.python.musculoskeletal_grf as grf_mod

    previous = get_contract_level()
    set_contract_level(ContractLevel.OFF)
    try:
        for bad_tw in (True, float("nan"), "1", 1e8):
            with pytest.raises(PreconditionError):
                TemporalWrenchConfig(temporal_weight=bad_tw)  # type: ignore[arg-type]
        for bad_scale in (0.0, float("inf")):
            with pytest.raises(PreconditionError):
                TemporalWrenchConfig(wrench_equality_scale=bad_scale)
        with pytest.raises(PreconditionError):
            GroundReactionSettings(mu=float("nan"))
        with pytest.raises(PreconditionError):
            GroundReactionSettings(keep_external=1)  # type: ignore[arg-type]
        with pytest.raises(PreconditionError, match="prev_forces"):
            solve_contact_forces(
                np.array([0.0, 0.0, 0.0, 0.0, 800.0, 0.0]),
                _vertical_jacobian(),
                np.array([True]),
                temporal=TemporalWrenchConfig(
                    prev_forces=np.zeros((3, 3)), temporal_weight=1.0
                ),
            )
        with pytest.raises(TypeError, match="TemporalWrenchConfig"):
            solve_contact_forces(
                np.array([0.0, 0.0, 0.0, 0.0, 800.0, 0.0]),
                _vertical_jacobian(),
                np.array([True]),
                temporal={"temporal_weight": 1.0},  # type: ignore[arg-type]
            )
        with pytest.raises(PreconditionError, match="GroundReactionSettings"):
            grf_mod.estimate_ground_reactions(
                None,
                np.zeros(15),
                {},
                settings="bad",  # type: ignore[arg-type]
            )
    finally:
        set_contract_level(previous)


def test_default_wrench_equality_scale_achieves_near_zero_residual() -> None:
    required = np.array([0.0, 0.0, 0.0, 50.0, 800.0, 0.0])
    jac = np.zeros((2, 3, 6))
    jac[:, 1, 4] = 1.0
    jac[0, 1, 3] = 0.2
    jac[1, 1, 3] = -0.2
    active = np.array([True, True])
    # At unit equality scale the default ridge outranks the wrench block; the
    # preservation guard refuses the frame instead of returning it.
    with pytest.raises(PreconditionError, match="net-wrench"):
        solve_contact_forces(
            required,
            jac,
            active,
            ridge=5e-2,
            temporal=TemporalWrenchConfig(wrench_equality_scale=1.0),
        )
    _, _, resid_scaled = solve_contact_forces(required, jac, active, ridge=5e-2)
    assert resid_scaled < 1e-6


def test_estimate_ground_reactions_forwards_temporal_weight_and_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.engines.physics_engines.opensim.python.musculoskeletal_grf as grf_mod

    recorded: list[TemporalWrenchConfig | None] = []
    forwarded: list[tuple[float, float]] = []

    class _ArrObj:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def to_numpy(self) -> np.ndarray:
            return self._arr

    class _FakeBody:
        def __init__(self, pos: np.ndarray) -> None:
            self._pos = pos

        def findStationLocationInGround(self, _st: Any, _loc: Any) -> _ArrObj:
            return _ArrObj(self._pos)

    class _FakeCoord:
        def __init__(self, name: str) -> None:
            self._name = name

        def getName(self) -> str:
            return self._name

        def setSpeedValue(self, _st: Any, _val: float) -> None:
            return None

        def setValue(self, _st: Any, _val: float, _enforce: bool = False) -> None:
            return None

    class _FakeSet:
        def __init__(self, items: dict[str, Any]) -> None:
            self._items = items

        def __iter__(self) -> Any:
            return iter(self._items.values())

        def get(self, name: str) -> Any:
            return self._items[name]

    class _FakeU:
        def setToZero(self) -> None:
            return None

        def to_numpy(self) -> np.ndarray:
            return np.zeros(6)

        def set(self, _idx: int, _val: float) -> None:
            return None

    class _FakeState:
        def setTime(self, _t: float) -> None:
            return None

        def updU(self) -> _FakeU:
            return _FakeU()

        def getU(self) -> _FakeU:
            return _FakeU()

        def getNU(self) -> int:
            return 6

    class _FakeModel:
        def __init__(self) -> None:
            self._coords = _FakeSet(
                {c: _FakeCoord(c) for c in grf_mod.ROOT_COORDINATES}
            )
            self._bodies = _FakeSet(
                {
                    "pelvis": _FakeBody(np.zeros(3)),
                    "calcn_r": _FakeBody(np.zeros(3)),
                    "toes_r": _FakeBody(np.zeros(3)),
                    "calcn_l": _FakeBody(np.zeros(3)),
                    "toes_l": _FakeBody(np.zeros(3)),
                }
            )

        def initSystem(self) -> _FakeState:
            return _FakeState()

        def getCoordinateSet(self) -> _FakeSet:
            return self._coords

        def getBodySet(self) -> _FakeSet:
            return self._bodies

        def realizePosition(self, _st: Any) -> None:
            return None

        def realizeVelocity(self, _st: Any) -> None:
            return None

    class _FakeSolver:
        def __init__(self, _model: Any) -> None:
            pass

        def solve(self, _st: Any, _udot: Any) -> _ArrObj:
            return _ArrObj(np.array([0.0, 0.0, 0.0, 0.0, 800.0, 0.0]))

    class _FakeOsim:
        InverseDynamicsSolver = _FakeSolver

        @staticmethod
        def Vec3(*vals: float) -> tuple[float, ...]:
            return vals

        @staticmethod
        def Vector(_n: int, _val: float) -> _FakeU:
            return _FakeU()

    monkeypatch.setattr(grf_mod, "import_opensim", lambda: _FakeOsim)
    monkeypatch.setattr(
        grf_mod, "_force_free_copy", lambda model, keep_external=False: model
    )
    monkeypatch.setattr(
        grf_mod,
        "_mobility_indices",
        lambda _m, _s, names: {n: i for i, n in enumerate(names)},
    )
    monkeypatch.setattr(
        grf_mod, "_root_jacobian", lambda _rc, _s, _pp, n_pts: np.zeros((n_pts, 3, 6))
    )
    monkeypatch.setattr(grf_mod, "_spin_generalised", lambda _f, _rc, _s: np.zeros(6))

    def _spy_solve(
        required: np.ndarray,
        jacobians: np.ndarray,
        active: np.ndarray,
        *,
        temporal: TemporalWrenchConfig | None = None,
        mu: float = DEFAULT_FRICTION,
        ridge: float = DEFAULT_RIDGE,
        **_kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        recorded.append(temporal)
        forwarded.append((mu, ridge))
        n_pts = jacobians.shape[0]
        return np.ones((n_pts, 3)) * 100.0, np.zeros(n_pts), 0.0

    monkeypatch.setattr(grf_mod, "solve_contact_forces", _spy_solve)

    times = np.linspace(0.0, 0.14, 15)
    coords = {c: np.zeros(15) for c in grf_mod.ROOT_COORDINATES}
    grf_mod.estimate_ground_reactions(
        _FakeModel(),
        times,
        coords,
        settings=GroundReactionSettings(
            mu=0.8, ridge=1e-3, temporal_weight=0.25, wrench_equality_scale=5e3
        ),
    )
    assert len(recorded) == 15
    assert forwarded == [(pytest.approx(0.8), pytest.approx(1e-3))] * 15
    assert recorded[0] is not None and recorded[0].prev_forces is None
    assert recorded[1] is not None and recorded[1].prev_forces is not None
    assert all(
        cfg is not None
        and cfg.temporal_weight == pytest.approx(0.25)
        and cfg.wrench_equality_scale == pytest.approx(5e3)
        for cfg in recorded
    )


@pytest.mark.parametrize("field", ["temporal_weight", "wrench_equality_scale"])
@pytest.mark.parametrize("bad", [True, False, "1.0", None, [1.0]])
def test_temporal_config_rejects_bool_and_non_real(field: str, bad: Any) -> None:
    """A bool or non-number weight fails closed with a named PreconditionError."""
    with pytest.raises(PreconditionError, match=field):
        TemporalWrenchConfig(**{field: bad})


def test_ground_reaction_settings_defaults_come_from_module_settings() -> None:
    settings = GroundReactionSettings()
    assert settings.mu == DEFAULT_FRICTION
    assert settings.height_tol_m == DEFAULT_CONTACT_HEIGHT_TOL_M
    assert settings.ridge == DEFAULT_RIDGE
    assert settings.keep_external is False
    assert settings.temporal_weight == DEFAULT_TEMPORAL_WEIGHT
    assert settings.wrench_equality_scale == DEFAULT_WRENCH_EQUALITY_SCALE


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("mu", 0.0),
        ("mu", True),
        ("height_tol_m", -1e-3),
        ("height_tol_m", float("nan")),
        ("ridge", 0.0),
        ("ridge", "x"),
        ("keep_external", 1),
        ("temporal_weight", -1.0),
        ("temporal_weight", True),
        ("wrench_equality_scale", float("inf")),
    ],
)
def test_ground_reaction_settings_reject_bad_values(field: str, bad: Any) -> None:
    with pytest.raises(PreconditionError, match=field):
        GroundReactionSettings(**{field: bad})


def test_estimate_ground_reactions_signature_fits_the_parameter_budget() -> None:
    """Tuning keywords are grouped in ``GroundReactionSettings`` (no exception)."""
    import src.engines.physics_engines.opensim.python.musculoskeletal_grf as grf_mod

    budget = json.loads(ARCHITECTURE_BUDGET.read_text(encoding="utf-8"))
    params = inspect.signature(grf_mod.estimate_ground_reactions).parameters
    assert len(params) <= budget["max_parameters"]
    assert "settings" in params
    assert not {"mu", "ridge", "temporal_weight", "wrench_equality_scale"} & set(params)
    assert not any(
        entry["symbol"] == "estimate_ground_reactions" for entry in budget["exceptions"]
    )


def test_frame_context_takes_only_what_it_uses() -> None:
    """The per-frame helper has no unused ``state`` or settings tuple."""
    import src.engines.physics_engines.opensim.python.musculoskeletal_grf as grf_mod

    params = inspect.signature(grf_mod._frame_context).parameters
    assert list(params) == ["free", "mob", "pts"]


def test_default_contact_points_cover_both_feet() -> None:
    pts = default_contact_points()
    assert len(pts) == 8
    assert {p.foot for p in pts} == {"r", "l"}
    assert {p.body for p in pts} == {"calcn_r", "toes_r", "calcn_l", "toes_l"}


def test_summarize_solution_flags_reserves() -> None:
    t = np.linspace(0, 1, 11)
    acts = {
        "glmax1_r": np.full(11, 0.2),
        "soleus_r": np.linspace(0, 1, 11),
        "reserve_hip_flexion_r": np.full(11, 3.0),
        "upper_lumbar_extension": np.full(11, 10.0),
    }
    out = summarize_solution(t, acts, muscle_names=["glmax1_r", "soleus_r"])
    assert out["per_muscle"]["soleus_r"]["peak"] == pytest.approx(1.0)
    assert out["per_group"]["plantarflexors"]["n_muscles"] == 1
    assert out["reserve_torques"]["reserve_hip_flexion_r"]["rms"] == pytest.approx(3.0)
    assert out["upper_body_torques"]["upper_lumbar_extension"]["peak"] == 10.0
    assert out["reserve_rms_max"] == pytest.approx(3.0)
    assert out["muscles_saturated_fraction"] == pytest.approx(0.5)


def test_solve_window_validates() -> None:
    SolveWindow(0.0, 1.0)
    with pytest.raises(ValueError):
        SolveWindow(1.0, 1.0)


def test_build_model_has_muscles_club_and_golfer_mass() -> None:
    require_opensim()
    golf = (
        Path(__file__).resolve().parents[4]
        / "src/engines/physics_engines/opensim/models/golf_humanoid_scaled.osim"
    )
    try:
        ms.resolve_base_model()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    model, info = ms.build_musculoskeletal_model(golf)
    assert info["n_muscles"] == 80
    assert model.getBodySet().hasComponent("Club")
    assert info["total_mass_kg"] == pytest.approx(79.6987, rel=1e-3)
    kinds = set(info["actuator_kinds"].values())
    assert kinds == {"upper", "reserve"}
    assert not model.getCoordinateSet().get("wrist_flex_r").get_locked()
