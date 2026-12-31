# MuJoCo Engine

## Overview

MuJoCo (Multi-Joint dynamics with Contact) is a physics engine that aims to facilitate research and development in robotics, biomechanics, graphics and animation, and other areas where fast and accurate simulation is needed.

## Key Features in Suite

- High-fidelity contact modeling.
- Support for complex humanoid golf models.
- Fast simulation speed suitable for optimization loops.

## Twist Reference Point

`ScrewKinematicsAnalyzer.compute_twist` evaluates the MuJoCo Jacobian at
the requested world point in metres, defaulting to the body centre of mass
(`xipos`). At a fixed pose the linear velocity there is the origin velocity
plus angular velocity crossed with the world offset. Pairing a COM velocity
with the origin coordinates previously displaced the inferred screw axis.

Run `python3 -m pytest tests/unit/engines/mujoco/test_twist_reference.py`.
For a synthetic vertical hinge at 2 rad/s, a point 1 m along world y must
move at −2 m/s along x and the pivot must be stationary. The inferred axis
must pass through the same pivot for all tested points. These instantaneous
kinematics use no calibration or time integration.

## Usage

Located in `src/engines/physics_engines/mujoco/`.

The engine adapter is `MuJoCoPhysicsEngine` in
`src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py`.
Launch the humanoid golf GUI from the repository root:

```bash
python -m src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf
```
