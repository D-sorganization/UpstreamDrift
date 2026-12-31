# Pendulum Models

## Overview

Simplified pendulum models (Double Pendulum) used for teaching the fundamental physics of the golf swing.

## Key Features in Suite

- Pure Python/JavaScript implementations.
- Visualizations for understanding parametric effects.
- Good for educational purposes and verifying basic physics principles.

## Usage

Located in `src/engines/pendulum_models/`.

## Double Pendulum Clubhead Twist

The planar adapter uses x forward, y up and z lateral, with the shoulder
fixed at the origin. Angles start at the downward vertical. Let r be the
shoulder-to-wrist vector and s the wrist-to-clubhead vector, both in metres.
For shoulder rate u and relative wrist rate v in rad/s, the clubhead angular
velocity is (u + v)ẑ and its linear velocity in m/s is
`u ẑ × r + (u + v) ẑ × s`. Applying the combined rate to both links lost the
translation when v = −u and misplaced the axis of wrist-only rotation.

The check uses the model's two segment lengths and compares linear velocity
with the central difference of clubhead position at ±1e-6 s, within 5e-10 m/s
on the synthetic cases. It also checks the wrist-only axis and pure translation.
It covers fixed-shoulder planar kinematics only. Run
`python -m pytest tests/unit/engines/pendulum/test_screw_kinematics.py`.
