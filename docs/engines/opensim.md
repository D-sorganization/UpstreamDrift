# OpenSim Engine

## Overview

OpenSim is a freely available software package for musculoskeletal modeling and simulation. It enables users to build models of the musculoskeletal system and create dynamic simulations of movement.

## Key Features in Suite

- **Inverse Kinematics**: Computes generalized coordinates that best match experimental marker data.
- **Inverse Dynamics**: Determines the generalized forces (e.g., net moments) that generate a given motion.
- **Static Optimization**: Estimates muscle activations and forces.
- **Muscle-Actuated Simulation**: Forward dynamics simulations driven by muscle actuators.

## Integration

The OpenSim implementation adheres to the `PhysicsEngine` protocol, allowing interchangeable usage within the Golf Modeling Suite.

## Usage

Located in `src/engines/physics_engines/opensim/`.

### Python Access

```python
from src.engines.physics_engines.opensim.python.opensim_physics_engine import (
    OpenSimPhysicsEngine,
)

engine = OpenSimPhysicsEngine()
engine.load_from_path("path/to/model.osim")
engine.reset()
engine.step(0.01)
```

### GUI

Launch the OpenSim-specific diagnostic GUI:

```bash
python src/engines/physics_engines/opensim/python/opensim_gui.py
```

## Continuous Effort and Rate Limits

The OpenSim tour matching profile represents actuator effort as a polynomial
of degree at most six in local time u = t − time_origin_s. For a rotational
actuator, effort is in N m and its derivative is in N m/s. The bounds apply
throughout the closed interval from t = 0 to the profile duration in seconds.

`check_effort_and_rate_bounds` checks the uniform grid and both endpoints.
It also solves for real roots of the first and second derivatives with
NumPy, shifts the roots to global time and evaluates the profile at every
interior candidate. An absolute peak equal to its limit passes. The roots
are numerical estimates, so nearly repeated roots may lose precision.

The previous 100-point grid missed the peak of 4t(1 − t) on [0, 1] and
accepted a limit of 0.99995 N m. Reproduce the peak and rate checks with
`python -m pytest tests/unit/engines/opensim/test_effort_extrema.py`.
These synthetic checks cover polynomial bounds independently of native
OpenSim controller execution.
