# Shot Lab Distribution Comparison

Build the unsaved Matplotlib figure with the native physics wheel and
pinned Tools package available. Use a worker for interactive applications.

```python
from src.tools.shot_pattern_analysis.shot_lab import compare

figure = compare("fade", seed=42, count=1000)
```

Select fade, draw, low or high. Each group uses the same seed and count.
Pass left=True to change handedness, setup=False or residual=False to
isolate a source, or spreads=Spreads(...) from
[Shot Sampling](shot_lab_sampling.md) to edit assumed standard deviations.
See [Shot Lab Geometry](shot_lab_geometry.md) for sign conventions.

## Interpretation

Compare direction and ordering only. Landing plots right against forward
position in metres. The apex profile sorts valid flight peaks independently
within each group. Rank does not pair attempts. Launch angle and total spin
are paired per flight. The nominal D-plane panel connects club velocity
(path and attack) to the face normal (face and dynamic loft) in angular
coordinates. The cross marks the simulated start and elevation. This is
a projection, with no claim of linear interpolation of the launch.
Readouts are nominal. Ground and miss counts are per group. Retention
includes all attempts. No distances or dispersions are validated.

The header states the golfer's handedness. Each sample panel shows valid
over attempted flights per group and flags a group with fewer than 30 valid
flights. A group with no valid flight raises `ValueError` with its ground
and miss counts instead of drawing blank panels.

Run `python -m pytest tests/tools/shot_pattern_analysis/test_shot_lab_plots.py`
to check the plotted data for all four overlays, both hands, the setup and
residual switches, the counts, each plot warning and the error paths.
