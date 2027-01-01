"""Timestep-halving admission for coupled flexible-shaft solves (#17890).

Any solver can be checked: supply a function that runs one swing at a given step.
Passing means the reported numbers do not depend on the step. It does not validate
the shaft model or make a swing physically realizable.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from src.shared.python.core.physics_constants import MPH_TO_MPS
from src.shared.python.motion_matching.club_models import CLUBS
from src.shared.python.physics.coupled_shaft import CoupledHubShaft, HubDrive
from src.shared.python.physics.flexible_shaft import (
    ShaftMaterial,
    create_standard_shaft,
)
from src.shared.python.physics.generalized_alpha import positive_real

STEPS_PER_CYCLE = 30
#: Float rounding allowed at an inclusive limit; 0.0102 vs 0.0100 is 2 % + 5e-17.
_ROUNDOFF = 1e-12


@dataclass(frozen=True)
class HalvingTolerances:
    """Largest accepted change when the step is halved (inclusive)."""

    speed_mph: float
    strain_fraction: float
    load_fraction: float

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            positive_real(getattr(self, name), name)


#: Set per club in the epic #17860 contract. They currently coincide.
CLUB_TOLERANCES: dict[str, HalvingTolerances] = {
    "driver": HalvingTolerances(0.05, 0.02, 0.03),
    "iron7": HalvingTolerances(0.05, 0.02, 0.03),
}


def _nonnegative(value: float, name: str) -> float:
    if value != 0 or isinstance(value, bool):
        return positive_real(value, name)
    return float(value)


def _within(value: float, limit: float) -> bool:
    return value <= limit or math.isclose(value, limit, rel_tol=_ROUNDOFF)


@dataclass(frozen=True)
class SwingOutcome:
    """Results of one solve.

    ``peak_joint_loads_nm`` holds one absolute peak per joint in a fixed order.
    ``max_frequency_hz`` is the highest frequency the solver's model retains.
    Every scalar is stored as a finite Python float, so a solver's NumPy dtype
    cannot change a decision (unsigned subtraction would wrap).
    """

    head_speed_mph: float
    peak_strain: float
    peak_joint_loads_nm: tuple[float, ...]
    max_frequency_hz: float

    def __post_init__(self) -> None:
        for name in ("head_speed_mph", "max_frequency_hz"):
            object.__setattr__(self, name, positive_real(getattr(self, name), name))
        strain = _nonnegative(self.peak_strain, "peak_strain")
        object.__setattr__(self, "peak_strain", strain)
        loads = tuple(
            _nonnegative(load, "peak_joint_loads_nm")
            for load in self.peak_joint_loads_nm
        )
        if not loads:
            raise ValueError("At least one joint load is required")
        object.__setattr__(self, "peak_joint_loads_nm", loads)


@dataclass(frozen=True)
class HalvingReport:
    """Changes from ``step_s`` to half of it, relative to the finer solve.

    ``failures`` lists every failed criterion: step, speed, strain, load.
    """

    club: str
    step_s: float
    step_limit_s: float
    speed_change_mph: float
    strain_change: float
    load_changes: tuple[float, ...]
    failures: tuple[str, ...]

    @property
    def passed(self) -> bool:
        """Whether the step is resolved and every change is within tolerance."""
        return not self.failures


Solver = Callable[[float], SwingOutcome]


def step_limit_s(max_frequency_hz: float) -> float:
    """Largest accepted step, ``1 / (30 f_max)``."""
    return 1 / (STEPS_PER_CYCLE * positive_real(max_frequency_hz, "max_frequency_hz"))


def _relative(coarse: float, fine: float) -> float:
    if coarse == fine:
        return 0.0
    return abs(coarse - fine) / fine if fine else math.inf


def _require_club(club: str) -> None:
    if club not in CLUB_TOLERANCES:
        raise ValueError(f"Unknown club {club!r}. Use one of {sorted(CLUB_TOLERANCES)}")


def timestep_halving(club: str, solve: Solver, step_s: float) -> HalvingReport:
    """Solve at ``step_s`` and half of it, and test the changes for this club.

    A failed solve propagates its own error, so it can never read as converged.

    Raises:
        TypeError: If the step is not a real number.
        ValueError: For an unknown club, an invalid step or unequal joint counts.
    """
    _require_club(club)
    step = positive_real(step_s, "step_s")
    limits = CLUB_TOLERANCES[club]
    coarse, fine = solve(step), solve(step / 2)
    if len(coarse.peak_joint_loads_nm) != len(fine.peak_joint_loads_nm):
        raise ValueError("Both solves must report the same joint loads")

    limit = step_limit_s(max(coarse.max_frequency_hz, fine.max_frequency_hz))
    speed = abs(coarse.head_speed_mph - fine.head_speed_mph)
    strain = _relative(coarse.peak_strain, fine.peak_strain)
    pairs = zip(coarse.peak_joint_loads_nm, fine.peak_joint_loads_nm, strict=True)
    loads = tuple(_relative(a, b) for a, b in pairs)
    checks = (
        ("step", _within(step, limit)),
        ("speed", _within(speed, limits.speed_mph)),
        ("strain", _within(strain, limits.strain_fraction)),
        ("load", _within(max(loads), limits.load_fraction)),
    )
    failures = tuple(name for name, ok in checks if not ok)
    return HalvingReport(club, step, limit, speed, strain, loads, failures)


#: Round synthetic values, not fitted to any golfer or capture.
REFERENCE_DRIVE = HubDrive(
    inertia_kg_m2=1.0, radius_m=0.6, peak_torque_nm=300.0, duration_s=0.25
)
_REFERENCE_MATERIAL = {
    "driver": ShaftMaterial.GRAPHITE,
    "iron7": ShaftMaterial.STEEL,
}


def reference_solver(club: str) -> Solver:
    """Synthetic hub-driven club for checking the diagnostic without an engine."""
    _require_club(club)
    spec = CLUBS[club]
    shaft = create_standard_shaft(_REFERENCE_MATERIAL[club], spec.length_m)
    model = CoupledHubShaft(shaft, spec.head_mass_kg, REFERENCE_DRIVE)

    def solve(step_s: float) -> SwingOutcome:
        response = model.solve(step_s)
        return SwingOutcome(
            response.head_speed_mps / float(MPH_TO_MPS),
            response.peak_strain,
            (response.peak_reaction_nm,),
            response.max_frequency_hz,
        )

    return solve
