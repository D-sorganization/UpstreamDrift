# Shot Lab Integration Spike

## Forward Model

| Candidate | Decision and Reason |
| --- | --- |
| physics/swing_ball_flight_pipeline.py | Use its impact and flight dependencies directly for a batch. SwingBallFlightPipeline.run builds full trajectory metrics for each swing. Reserve that pathway for individual swing inspection. |
| tools/shot_pattern_analysis/physics.py | Reuse the right-positive convention and native impact solver. ShotPhysics.simulate is the baseline below. Its ShotOutcome lacks apex and the simulate signature has no strike offset, so extend the shared delivery path before plotting. |
| api/routes/ball_flight.py | Reuse trajectory sample units for interchange. The simulation request starts at launch and compares models. Avoid one HTTP request per setup sample. |
| Shot Tracer | Keep saved trajectory import for single-shot comparison. Model disagreement is a different distribution from repeated shots under one model. |
| MuJoCo grip_modelling_tab.py | Keep weld wrench and hand synergy controls separate. Neither supplies an empirical grip-to-face transfer fraction. |
| [Intervention Planner](https://github.com/D-sorganization/UpstreamDrift/issues/16159) | Share the deterministic impact boundary only. No player fit, torque search or replay is needed for fixed geometric delivery. |
| [ADR-0029](../adr/0029-inverse-swing-optimization-core.md) | Exclude inverse optimization. Solving for a desired landing would hide setup effects. |

## Recording Blockers

Desktop video_export.py provides VideoExporter and a metrics overlay, but
export_recorded_swing_video renders MuJoCo states. It cannot capture the
distribution panel or its labels. Feed composited Qt panel frames to the
encoder and verify codec availability and readable text in decoded frames.

Web has no captureStream or MediaRecorder implementation in ui/src.
Compose plots and labels into one same-origin canvas, check MIME support,
record its stream and verify playback of the downloaded file. A canvas-only
capture omits surrounding HTML. Both paths remain unproven and block release.
Check the first and last frames for Simulated, Assumed variability, Golfer
does not adapt, distance unvalidated (#15443), gains, both sets of spreads,
seed and sample count. Use synthetic inputs only.

## Synthetic Runtime

One warm Windows CPython 3.13 run with upstream_physics, serial impact
and first landing, took 2.01 s for 1,000 shots and 60.89 s for 10,000.
These are wall times on a shared machine. They exclude sampling, apex
extraction, plotting and encoding. Keep 1,000 as an explicit asynchronous
preview and 10,000 as a background export candidate. Remeasure the full
path before fixing budgets. Run from the repository root with the pinned
Tools submodule initialized and the native wheel installed.

```python
from timeit import timeit
from src.tools.shot_pattern_analysis.core import AnalysisConfig
from src.tools.shot_pattern_analysis.physics import ShotPhysics
engine, config = ShotPhysics(), AnalysisConfig()
def shot():
    return engine.simulate(face_deg=-1, path_deg=-3, config=config)
assert shot().carry_x_m > 0
for n in (1000, 10000):
    print(n, timeit(shot, number=n))
```
