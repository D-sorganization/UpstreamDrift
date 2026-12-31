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

## Showcase Clip Inputs

Use [showcase_clips](../../src/shared/python/physics/shot_clip.py) once for
a set of fade, draw, low and high clips. Neutral remains the reference
for height comparisons. Each preset restarts the same
seeded sampler with the selected handedness and both sources enabled.
The random draws are paired. The resulting setup values can differ because
the center and feasible interval depend on the preset.

```python
from src.shared.python.physics.shot_clip import showcase_clips
from src.shared.python.physics.shot_sampling import Spreads

clips = showcase_clips(spreads=Spreads(), seed=801, count=1000)
fade = clips[0]
```

For each clip, use its `attempts` in order and display its `burn_in_lines`
with the distribution. Preserve misses and ground contacts in the count.
The labels include the assumed transfer fractions, all eight input standard
deviations with units, seed and number of attempts. The export plan limits
each preset to 10,000 attempts, the proposed export size in #18163. This
bounds allocation while the app's video throughput remains unmeasured.

Run `python3 -m pytest tests/unit/physics/test_shot_clip.py` to compare each
clip with direct sampling for both hands, including zero spreads and misses.
These tests cover export inputs. Frame composition, encoding and playback
on Desktop and Web remain open under #18170.
