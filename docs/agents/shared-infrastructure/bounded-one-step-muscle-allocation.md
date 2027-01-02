### Bounded One-Step Muscle Allocation

`src/shared/python/biomechanics/muscle_allocation.py` exposes
`MuscleRecruitmentPath`, `MuscleAllocationResult`, and
`allocate_muscle_excitations`: a pure-Python bounded single-step allocator
that consumes desired generalized effort and returns, but does not apply, a
raw excitation candidate. It reuses `ActivationDynamics`, `HillMuscleModel`,
and `EquilibriumSolver`; callers provide named moment arms, effort units,
tolerances, bounds, rate limits, and immutable prior state. Effective
activation-kernel floor values are reported separately from raw commands.
This analytic quasistatic prototype has only a two-muscle/three-coordinate
fixture; it is not an efficient or qualified full-body controller. See
chapter39 and `docs/development/feedback_controls/F08_MUSCLE_RECRUITMENT_TURNOVER.md`.
