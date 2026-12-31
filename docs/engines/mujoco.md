# MuJoCo Engine

## Overview

MuJoCo (Multi-Joint dynamics with Contact) is a physics engine that aims to facilitate research and development in robotics, biomechanics, graphics and animation, and other areas where fast and accurate simulation is needed.

## Key Features in Suite

- High-fidelity contact modeling.
- Support for complex humanoid golf models.
- Fast simulation speed suitable for optimization loops.

## Usage

Located in `src/engines/physics_engines/mujoco/`.

The engine adapter is `MuJoCoPhysicsEngine` in
`src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py`.
Launch the humanoid golf GUI from the repository root:

```bash
python -m src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf
```

## Body Position Jacobian Check

`PhysicsValidator.verify_jacobian` checks the world position of the body origin
in metres. For each unit generalized velocity direction `e_i`, MuJoCo's
`mj_integratePos` displaces the configuration by ±h along that direction.
The central difference `(x(q+) − x(q−)) / (2h)` estimates column i of
`mj_jacBody`'s translational Jacobian, in metres per radian or metres per
metre. The default step is 1e-8. The Frobenius norm of the difference must
be below 1e-6 by default. This check excludes the rotational Jacobian.

Directly perturbing position coordinates produced errors above 1 on the
synthetic ball and free joints because a quaternion stores four components
for three angular velocities. Reproduce these cases and the hinge control
with `python -m pytest tests/unit/physics/test_mujoco_jacobian_validation.py`.
