# UD-D-07: Drake and Pinocchio GUI Analyzers Label Gravity Holding Torque as "ZVCF" and Exclude Damping From ZTCF

| Field                    | Value                                                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-D-07`                                                                                                    |
| Severity                 | Medium                                                                                                       |
| Category                 | docs-vs-code                                                                                                 |
| Auditor Confidence       | Confirmed-Reproduced                                                                                         |
| Independent Verification | Confirmed by independent verifier                                                                            |
| Domain                   | [UD-D](../domains/UD-D.md) — Pinocchio and Drake Engine Layers, Engine Protocol and Cross-Engine Consistency |
| Suggested Issue Template | Bug                                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                                        |
| Size                     | M                                                                                                            |
| Suggested Assignee       | Low-level agent                                                                                              |
| Wave                     | 2                                                                                                            |
| Depends On               | `UD-D-01`                                                                                                    |
| Related                  | None                                                                                                         |
| Shares Files With        | `UD-Q-02`                                                                                                    |
| Owner Decision Needed    | No                                                                                                           |
| Prior Coverage           | None found.                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                               |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

The ZVCF half is the same defect as UD-Q-02, which is broader (it adds MuJoCo, the Docker helper and the help pages), so this is marked as its duplicate.

**The damping half is not covered by UD-Q-02 and must not be lost.** On a two-link model with damping 1.2/0.6, the Pinocchio GUI analyzer's ZTCF is [-22.49, 69.43] rad/s², while the Pinocchio adapter gives [-42.56, 120.87] for the same state. The Drake GUI analyzer returns the same undamped value, against the same plant truth. The Pinocchio GUI simulation loop also calls `pin.aba` without a damping torque, by reading. The Drake recorder returned the N·m holding torque for `zvcf_accel`.

This finding's rule that a missing series returns an empty array is the safer choice than UD-Q-02's proposal to raise.

## Locations

- `src/engines/physics_engines/drake/python/src/drake_analysis.py` (lines 38-47)
- `src/engines/physics_engines/drake/python/src/drake_ui_mixin.py` (lines 346)
- `src/engines/physics_engines/pinocchio/python/pinocchio_golf/gui_ui_setup.py` (lines 237)
- `src/engines/physics_engines/pinocchio/python/pinocchio_golf/induced_acceleration.py` (lines 79)

## Problem

Both GUI analyzers define a counterfactual called `zvcf_torque` as the generalized gravity torque `g(q)` ("forces to
hold static posture"). Both GUI recorders then return that series when asked for `zvcf_accel`, the key the shared
live-plot widget offers as "ZVCF (Applied Control)". SPEC §4 defines ZVCF as the control component `M⁻¹τ`, an
acceleration. Separately, the Pinocchio GUI analyzer and the Pinocchio GUI simulation loop call `pin.aba` without
the joint-damping torque, so the GUI's ZTCF and "total" differ from the Pinocchio adapter's for the same model.

## Evidence

```python
# induced_acceleration.py
192:        ztcf_accel = pin.aba(self.model, self._temp_data, q, v, np.zeros(self.nv))
...
196:        # If we define ZVCF as "Forces to hold static posture" => a=0, v=0 => tau = G.
198:        zvcf_torque = pin.computeGeneralizedGravity(self.model, self._temp_data, q)
```

```python
# pinocchio_recorder.py
103:        if field_name == "zvcf_accel":
104:            # Assuming torque is stored here for now or adapt
105:            return self.get_counterfactual_series("zvcf_torque")
```

```python
# drake_analysis.py
263:        if field_name == "zvcf_accel":
...
266:            return self.get_counterfactual_series("zvcf_torque")
```

`widgets.py:154`: `"ZVCF (Applied Control)": "zvcf_accel",`.

`../evidence/UD-D/t10_gui_analyzer_and_cop.py.txt` on the damped fixture:

```
(a) GUI analyzer 'ztcf_accel'   [-10.217033  22.631081]  adapter compute_ztcf [-14.653202  39.122608]
    GUI analyzer 'zvcf_torque'  [13.799172  1.159621] [N*m] = g(q) [13.799172  1.159621]
    SPEC §4 ZVCF = M^-1 tau      [ 2.709749 -9.241817] [rad/s^2]
    GUI 'total'                 [-7.507284 13.389264]  damped plant truth [-11.943454  29.880791]
```

The Drake analyzer's ZTCF uses the same gravity-only bias as UD-D-01 (`drake_analysis.py:38-47,113-121`).

## Why It Is Wrong

- SPEC.md §4 (lines 71–76): "ZVCF is the control component ... `G(x)u`"; AGENTS.md "ZTCF is the drift component and
  ZVCF is the control component" (normative).
- A torque in N·m is returned under a key and plot label that promise an acceleration.
- ZTCF must retain "velocity-dependent ... terms of the declared plant" (SPEC §4); the GUI drops damping.

## Impact

In the standalone Drake and Pinocchio GUIs, selecting "ZVCF (Applied Control)" plots `g(q)` in N·m on an
acceleration axis; the counterfactual dual plot labels it "ZVCF Torque (Zero Velocity)". GUI ZTCF for the shipped
golfer omits 2 N·m·s/rad of damping per joint, so the same engine gives two ZTCF values depending on whether the
adapter or the GUI computed it. The Pinocchio GUI's simulated motion is likewise undamped.

## Fix Specification

1. Rename the analyzer output key `zvcf_torque` → `gravity_holding_torque` in both analyzers and update the two
   combo boxes (`gui_ui_setup.py:237`, `drake_ui_mixin.py:346`) and plot label in `comparison.py` to
   "Static Gravity Holding Torque (N·m)". Keep a read-only alias for one release with a `DeprecationWarning`.
2. Add a real `zvcf_accel` to both analyzers' `compute_counterfactuals`: accept the applied generalized force `tau`
   and return `M⁻¹ tau` (Pinocchio: `aba(q, 0, tau) − aba(q, 0, 0)`, already available as
   `compute_specific_control`; Drake: `compute_specific_control`).
3. In both recorders, make `get_time_series("zvcf_accel")` return the `zvcf_accel` series, or an empty array when it
   was not recorded. Never return `zvcf_torque`.
4. Pinocchio GUI: route `_advance_physics` and the analyzer's ABA calls through one helper that adds
   `-model.damping * v` (reuse `PinocchioPhysicsEngine._joint_damping_torque` logic by extracting it to a
   module-level function in the adapter module and importing it), so GUI dynamics equal adapter dynamics.
5. Drake GUI analyzer: use `passive_external_forces` from UD-D-01 in `_calc_bias_term`; add a `"passive"` component
   to `compute_components` so `gravity + velocity + passive + control = total`.

## Tests to Add

- `tests/unit/engines/pinocchio/test_induced_acceleration_spec4.py` (`requires_pinocchio`, headless): on the damped
  fixture, analyzer `ztcf_accel` equals adapter `compute_ztcf` (1e-10); `zvcf_accel` equals `M⁻¹τ` (1e-10);
  `ztcf_accel + zvcf_accel` equals the damped plant acceleration; result has no key named `zvcf_torque`.
- `tests/unit/engines/pinocchio/test_pinocchio_recorder_keys.py` (no engine needed): a recorder holding only
  `gravity_holding_torque` returns an empty series for `zvcf_accel`.
- Same pair for Drake (`requires_drake`).

## Acceptance Criteria

- [ ] No code path returns a torque series for the key `zvcf_accel`.
- [ ] GUI analyzer ZTCF equals adapter ZTCF on the damped fixture for both engines.
- [ ] Plot and combo labels no longer call `g(q)` "ZVCF".

## Size and Dependencies

M. Drake part depends on UD-D-01.

## Reproduction Scripts

- [`t10_gui_analyzer_and_cop.py.txt`](../evidence/UD-D/t10_gui_analyzer_and_cop.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
