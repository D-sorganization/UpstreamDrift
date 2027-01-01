"""Shared muscle-level fixtures for the NSX-94 tests (#12723).

* :func:`elbow_frame` -- the NSX-73 three-muscle Hill elbow
  (``create_elbow_muscle_system``): constant moment arms ``[0.04, 0.03, -0.035]``
  m, isometric forces per unit activation ``[1000, 800, 1200]`` N, zero passive
  force at optimal fibre length.  Rank one, nullity two.
* :func:`pair_frame` -- an ideal antagonistic pair with equal ``F_max`` and
  moment arms ``+r`` / ``-r``.  Its co-contraction sub-fibre is a single point,
  which makes every closed form below exact.
* :class:`OneJoint` -- a one-coordinate rigid body (inertia ``I``, viscous
  damping ``B``) in the model-function view the NSX-84 routine differences.
* :func:`pair_variance_model` / :func:`pair_sweep_config` -- the closed loop
  the pair's variance-versus-co-contraction curve is propagated through.

The numbers are invented fixture values that demonstrate a mechanism; none is a
physiological or golfer measurement.
"""

from __future__ import annotations

import numpy as np

from src.shared.python.biomechanics.hill_muscle import MuscleState
from src.shared.python.biomechanics.multi_muscle import create_elbow_muscle_system
from src.shared.python.loop_nullspace import tangent_linearization as tl
from src.shared.python.loop_nullspace.evidence import InputProvenance, ModelProvenance
from src.shared.python.loop_nullspace.muscle_cocontraction import SweepConfig
from src.shared.python.loop_nullspace.muscle_frame import MuscleFrame, TendonKind
from src.shared.python.loop_nullspace.muscle_noise import muscle_noise_spec
from src.shared.python.loop_nullspace.muscle_stiffness import StiffnessModel
from src.shared.python.loop_nullspace.muscle_variance import VarianceModel
from src.shared.python.perturbation.disturbance import (
    DisturbanceSpec,
    InjectionStage,
    Spectrum,
)

MODEL = ModelProvenance("muscle-fixture", "1")
INPUT = InputProvenance("fixture", "nsx94-tests")

PAIR_ARM = 0.04  # m
PAIR_FORCE = 1000.0  # N per unit activation
PAIR_RHO = 50.0  # 1/m, declared force-proportional SRS slope (fixture value)
PAIR_KAPPA = 0.05  # sqrt(s), declared signal-dependent noise slope
EXTERNAL_PSD = 1.0  # N^2 m^2 s
INERTIA = 0.1  # kg m^2
DAMPING = 4.0  # N m s / rad
VARIANCE_DT = 2e-3  # s
VARIANCE_STEPS = 1500

_STATES = {"biceps": (0.15, 0.0), "brachialis": (0.12, 0.0), "triceps": (0.18, 0.0)}


def elbow_frame() -> MuscleFrame:
    system = create_elbow_muscle_system(enable_rust=False)
    names = tuple(system.muscle_names)
    muscles = {**system.agonist.muscles, **system.antagonist.muscles}
    arms = {**system.agonist.attachments, **system.antagonist.attachments}
    f_unit = np.array(
        [
            muscles[n].compute_force(
                MuscleState(activation=1.0, l_CE=_STATES[n][0], v_CE=0.0, l_MT=0.0)
            )
            for n in names
        ]
    )
    r = np.array([[arms[n].moment_arm] for n in names])
    f_max = np.array([muscles[n].params.F_max for n in names])
    return MuscleFrame(
        names=names,
        coordinates=("elbow_flexion",),
        moment_arms=r,
        activation_grid=np.array([0.0, 1.0]),
        force_grid=np.array([np.zeros(3), f_unit]),
        max_isometric_force=f_max,
        tendon=TendonKind.RIGID,
        engine="fixture",
        model_provenance=MODEL,
        input_provenance=INPUT,
    )


def pair_frame() -> MuscleFrame:
    return MuscleFrame(
        names=("flexor", "extensor"),
        coordinates=("joint",),
        moment_arms=np.array([[PAIR_ARM], [-PAIR_ARM]]),
        activation_grid=np.array([0.0, 1.0]),
        force_grid=np.array([[0.0, 0.0], [PAIR_FORCE, PAIR_FORCE]]),
        max_isometric_force=np.array([PAIR_FORCE, PAIR_FORCE]),
        tendon=TendonKind.RIGID,
        engine="fixture",
        model_provenance=MODEL,
        input_provenance=INPUT,
    )


class OneJoint:
    """``M = I``, ``h = B v``; no closure rows, so ``constrained = free``."""

    def mass_matrix(self, q: np.ndarray) -> np.ndarray:
        return np.array([[INERTIA]])

    def bias_forces(self, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.array([DAMPING * float(v[0])])

    def closure_jacobian(self, q: np.ndarray) -> np.ndarray:
        return np.zeros((0, 1))

    def closure_drift(self, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.zeros(0)


def pair_variance_model() -> VarianceModel:
    """The :class:`OneJoint` loop under the white external torque ``EXTERNAL_PSD``."""
    manifold = tl.EuclideanManifold(1)
    routine = tl.FiniteDifferenceDerivatives(OneJoint(), manifold)
    q, v, tau = np.array([0.4]), np.array([0.0]), np.array([1.0])
    return VarianceModel(
        derivs=routine.constrained_acceleration_derivatives(q, v, tau),
        q=q,
        v=v,
        manifold=manifold,
        basis_field=lambda _q: np.array([[1.0]]),
        coordinate_indices=(0,),
        dt=VARIANCE_DT,
        n_steps=VARIANCE_STEPS,
        outcome_rows=np.array([[1.0, 0.0]]),
        external=DisturbanceSpec(
            name="external-torque",
            stage=InjectionStage.TORQUE,
            channels=("joint",),
            units="N m",
            covariance=np.array([[EXTERNAL_PSD]]),
            spectrum=Spectrum.WHITE,
        ),
        initial_covariance=np.zeros((2, 2)),
        outcome_units="rad",
    )


def pair_sweep_config(
    frame: MuscleFrame, *, kappa: float, stiffness: bool, n_levels: int = 13
) -> SweepConfig:
    """Declared noise slope ``kappa`` and, optionally, force-proportional SRS."""
    return SweepConfig(
        noise=muscle_noise_spec(frame, kappa=kappa),
        dt=VARIANCE_DT,
        stiffness_model=StiffnessModel.FORCE_PROPORTIONAL if stiffness else None,
        force_gain=PAIR_RHO if stiffness else None,
        n_levels=n_levels,
    )
