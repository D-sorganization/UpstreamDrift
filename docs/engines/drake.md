# Drake Engine

## Overview

Drake is a C++ toolbox started at MIT and now led by the Toyota Research Institute. It provides a flexible framework for modeling dynamic systems and solving control problems.

## Key Features in Suite

- Rigorous physical validity.
- Advanced visualization tools.
- Robust solver integration.

## Usage

Located in `src/engines/physics_engines/drake/`.

The engine adapter is `DrakePhysicsEngine` in
`src/engines/physics_engines/drake/python/drake_physics_engine.py`.
Launch the Drake dashboard from the repository root:

```bash
python -m src.engines.physics_engines.drake.python
```

## Translational Manipulability

`DrakeManipulabilityAnalyzer.compute_metrics` evaluates each body origin in
the world frame. Drake's translational velocity Jacobian $J$ maps generalized
velocities to linear velocity in m/s. For a unit Euclidean ball of generalized
velocities, the Cartesian axes are the columns of $U$ in $J=U\\Sigma V^T$.
The mobility radii are the singular values in descending order. Their product
is the manipulability index. The reciprocal force radii assume a unit ball
of generalized effort. Mixed angular and translational joint scales affect
these diagnostics, so the force axes do not predict measured force limits.

The implementation takes the SVD of the transpose using the shared spatial
algebra helper. Flooring eigenvalues of $JJ^T$ before testing rank previously
gave a welded body three positive radii. A body now needs three radii with
the smallest above $10^{-9}$. The existing condition number check warns
above $10^6$ and excludes values above $10^{10}$. Isotropy is the reciprocal
of the condition number.

The synthetic prismatic chain has joint axes $(1,0,0)$, $(0.6,0.8,0)$ and
$(0,0,1)$. Its tip must have condition number 2 and index 0.8. A coplanar
chain must yield no three-dimensional ellipsoid. No calibration or motion
capture is required. Reproduce with
`python3 -m pytest tests/unit/engines/drake/test_manipulability.py`.
