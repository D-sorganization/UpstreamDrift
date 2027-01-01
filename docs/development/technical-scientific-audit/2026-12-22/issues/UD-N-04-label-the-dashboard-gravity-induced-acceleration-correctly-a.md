# UD-N-04: Label the Dashboard "Gravity" Induced Acceleration Correctly and Compute It

| Field                    | Value                                                                                                            |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-N-04`                                                                                                        |
| Severity                 | High                                                                                                             |
| Category                 | implementation-bug                                                                                               |
| Auditor Confidence       | Confirmed-Reproduced                                                                                             |
| Independent Verification | Partially confirmed by independent verifier (see Verification Notes)                                             |
| Domain                   | [UD-N](../domains/UD-N.md) — Analytics Tools: Shot Patterns, Launch Monitors, Putting, Strokes Gained, Reporting |
| Suggested Issue Template | Bug                                                                                                              |
| Suggested Labels         | `bug`, `needs-triage`                                                                                            |
| Size                     | S                                                                                                                |
| Suggested Assignee       | Senior agent or interactive session                                                                              |
| Wave                     | 1                                                                                                                |
| Depends On               | `UD-N-01`                                                                                                        |
| Related                  | None                                                                                                             |
| Shares Files With        | `UD-A-06`, `UD-N-08`, `UD-N-09`                                                                                  |
| Owner Decision Needed    | No                                                                                                               |
| Prior Coverage           | none                                                                                                             |
| Baseline Commit          | `06eb3654b6e3`                                                                                                   |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

True: running the dashboard's post-hoc analysis on the repo's double-pendulum engine at joint speeds of 6 and 12 rad/s stores "gravity" = (34.6, −96.3) rad/s², identical to drift; the gravity-only value is (−4.19, −1.28). At rest the two agree. No "velocity" series is stored. The menu entry "Induced Acceleration (Gravity)" plots this, so High stands. Not true: that the dashboard shows the mislabelled "Total (Passive)" curve. Its breakdown menu calls a different, club-based plot. The joint breakdown plot is used by the Drake and Pinocchio GUIs, which store their own gravity and velocity series. The label is right for Drake and wrong for Pinocchio, whose total includes torque. **Fix error:** step 3 switches that plot to a "drift" series neither GUI stores, so their passive line would vanish. Update both GUIs in the same change.

## Locations

- `docs/help/analysis_tools_api.md`
- `src/shared/python/dashboard/_recorder_analysis.py` (lines 65-80)
- `src/shared/python/dashboard/_recorder_recording.py` (lines 111-160)
- `src/shared/python/dashboard/window.py` (lines 514-517)
- `src/shared/python/engine_core/_dynamics_interface.py` (lines 233-243)
- `src/shared/python/plotting/renderers/kinetics.py` (lines 669-671)

## Problem

The post-hoc analysis stores the **drift** acceleration (gravity + Coriolis/centrifugal + every other
passive term) under the key `"gravity"`, never produces the `"velocity"` component, and stores
drift + control under `"total"`. The dashboard then offers "Induced Acceleration (Gravity)" and a breakdown
plot whose legend reads "Gravity", "Velocity (Coriolis)" and "Total (Passive)". The curve labelled gravity
is the whole drift; the velocity curve is silently absent; the curve labelled "Total (Passive)" includes
the control acceleration.

## Evidence

`_recorder_analysis.py:65-80`:

```python
        self.data["induced_accelerations"]["gravity"] = (
            times_arr,
            np.array(drift_accels),
        )
        self.data["induced_accelerations"]["drift"] = (
            times_arr,
            np.array(drift_accels),
        )
        ...
        self.data["induced_accelerations"]["total"] = (
            times_arr,
            np.array(drift_accels) + np.array(control_accels),
        )
```

`kinetics.py:669-671`:

```python
        components = ["gravity", "velocity", "total"]
        linestyles = ["--", "-.", "-"]
        labels = ["Gravity", "Velocity (Coriolis)", "Total (Passive)"]
```

`window.py:514-517` plots `"gravity"` for the menu entry "Induced Acceleration (Gravity)".
Reproduction (`../evidence/UD-N/t7_dashboard_gravity.py.txt`: textbook planar double pendulum, state q = (0.3, 0.8) rad, v = (6, 12) rad/s, tau = (20, 5) N·m, run through `_AnalysisMixin.compute_analysis_post_hoc`):

```
keys: ['control', 'drift', 'gravity', 'total']
stored 'gravity'            : [ 165.52803376 -315.42008894]
true gravity-induced M^-1(-g): [ 0.19346503 -9.07099762]
true velocity-induced M^-1(-Cv): [ 165.33456873 -306.34909132]
stored 'drift'              : [ 165.52803376 -315.42008894]
stored 'total'              : [ 173.13167054 -323.32123048]  = drift + control (plotted as 'Total (Passive)')
'velocity' key present      : False
```

Refutation attempts: the live-recording path (`_recorder_recording.py:111-160`) writes only integer source
keys, so the string keys come from this post-hoc routine alone; no other writer of `"gravity"` or
`"velocity"` exists under `src/shared/python/dashboard` (grep). The interface already provides the right
primitive, `compute_gravity_only_acceleration(q)` (`engine_core/_dynamics_interface.py:233-243`, default
`M(q)⁻¹(−g(q))`).

## Why It Is Wrong

Induced-acceleration analysis attributes `q̈` to sources: `q̈ = M⁻¹(−g) + M⁻¹(−C v) + M⁻¹ τ` (gravity,
velocity-dependent, applied). SPEC §4 defines drift as the sum of the first two ("retaining the
velocity-dependent, gravity, and other autonomous terms"). Calling the sum "gravity" attributes centrifugal
and Coriolis effects — which dominate late in a golf downswing — to gravity. "Passive" means without
control; a series that adds `M⁻¹τ` is the total acceleration.

## Impact

Every user of the dashboard's Analysis tab after "Compute Analysis": the gravity plot overstates gravity by
the full velocity-dependent contribution (three orders of magnitude at the pendulum state above), the
breakdown plot misses one component and mislabels another. Any report built from
`get_induced_acceleration_series("gravity")` inherits the error.

## Fix Specification

1. In `compute_analysis_post_hoc`, after `self.engine.forward()`, compute `grav = self.engine.compute_gravity_only_acceleration(q)` and `velocity = drift - grav`; collect both per frame.
2. Store `"gravity" → grav`, `"velocity" → velocity`, keep `"drift" → drift` and `"control" → control`, and store the sum under two keys: `"passive" → drift` (alias) and `"total" → drift + control`.
3. In `kinetics.py::_plot_induced_breakdown` use components `["gravity", "velocity", "drift"]` with labels `["Gravity", "Velocity (Coriolis/Centrifugal)", "Drift (Passive Total)"]`, keep the separate "Control" line, and add a fifth line "Total" from `"total"`.
4. If an engine does not implement `compute_gravity_only_acceleration` (raises `NotImplementedError`/`AttributeError`), do not fall back to drift: omit the `"gravity"` and `"velocity"` keys and let the plot show its existing "No … data" text.
5. Engines with contact (ZTCF includes `Jᵀλ`): document in the docstring that `"velocity"` then also contains the constraint term, or name the key `"velocity_and_constraint"` when `get_capabilities().contact_forces` is not NONE.
6. Update the calculation reference page that documents the Analysis tab (`docs/help/analysis_tools_api.md` if it lists these plots) and the design-manual chapter for induced accelerations.

## Tests to Add

`tests/unit/dashboard/test_recorder_analysis.py`:

- `test_post_hoc_gravity_is_gravity_only` — double-pendulum stub engine as in `t7`; assert stored `"gravity"` equals `M⁻¹(−g)` and `"velocity"` equals `M⁻¹(−C v)` to 1e-9, and `gravity + velocity == drift`, `drift + control == total`.
- `test_post_hoc_gravity_at_rest_equals_drift` — with v = 0 the two coincide (limiting case).
  `tests/unit/plotting/test_kinetics_renderer.py::test_induced_breakdown_labels` — legend texts match the stored series (no "Total (Passive)" on a series that includes control).

## Acceptance Criteria

- [ ] On the reproduction state, `"gravity"` prints `[0.193, −9.071]` and `"velocity"` prints `[165.33, −306.35]`.
- [ ] No series named or labelled "gravity" contains velocity-dependent terms; no series labelled "passive" contains control.
- [ ] Engines without a gravity-only query produce no `"gravity"` key (no silent substitution).

## Size and Dependencies

S–M (≈80 lines with tests). Independent.

## Reproduction Scripts

- [`t7_dashboard_gravity.py.txt`](../evidence/UD-N/t7_dashboard_gravity.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
