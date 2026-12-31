# Shot Lab Sampling

[Shot Sampling](../../src/shared/python/physics/shot_sampling.py) extends
[Shot Lab Geometry](shot_lab_geometry.md). All spreads are assumed input
standard deviations before truncation. No fit, correlations or adaptation
are inferred. Aim and open alignment use 1° each, strong grip 2° and ball
position 10 mm. Independent residual face and path each use 0.5°, toe 4 mm
and height 3 mm. These are editable illustrative defaults.

## Replay and Convergence

A local seeded Python Random generator supplies eight uniforms per attempt.
Condition independent standard normals to ±3 and intersect setup intervals
with scenario bounds. Map u to Φ⁻¹(Φ(lower) + u(Φ(upper) − Φ(lower))),
then scale and shift. A zero spread keeps the input. Setup sets the arc
and transfer inputs before residual fields add to face, path and strike.
A disabled source still consumes its uniforms to preserve paired comparison.
Boundaries can shift the conditional mean. Reproduce with the same Python
version, scenario, spreads, seed, count and switches.

Run `python -m pytest tests/unit/physics/test_shot_sampling.py`. Test
prefix means at 1,000 and 10,000 against zero within four untruncated
standard errors, paired source removal and exact replay. This checks the
sampler, without claiming convergence of a measured shot distribution.
