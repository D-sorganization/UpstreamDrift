# UD-F-11: Record the Regulariser Actually Used and Reject Non-Finite Simulation Output

| Field                    | Value                                                                                                                                                                                                                          |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-F-11`                                                                                                                                                                                                                      |
| Severity                 | Medium                                                                                                                                                                                                                         |
| Category                 | docs-vs-code                                                                                                                                                                                                                   |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                                                                                                                           |
| Independent Verification | Not independently re-verified                                                                                                                                                                                                  |
| Domain                   | [UD-F](../domains/UD-F.md) — Simscape Multibody Models and MATLAB Analysis Code                                                                                                                                                |
| Suggested Issue Template | Bug                                                                                                                                                                                                                            |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                                                                                                                          |
| Size                     | M                                                                                                                                                                                                                              |
| Suggested Assignee       | Low-level agent                                                                                                                                                                                                                |
| Wave                     | 2                                                                                                                                                                                                                              |
| Depends On               | None                                                                                                                                                                                                                           |
| Related                  | None                                                                                                                                                                                                                           |
| Shares Files With        | `UD-F-05`, `UD-F-10`                                                                                                                                                                                                           |
| Owner Decision Needed    | No                                                                                                                                                                                                                             |
| Prior Coverage           | partly disclosed — `docs/development/simscape_tour_matching/native_evidence/README.md:3` says "Actuator-torque extraction and full-swing fitting remain unqualified"; the guide and the result labels do not carry that caveat |
| Baseline Commit          | `06eb3654b6e3`                                                                                                                                                                                                                 |

## Locations

- `docs/development/simscape_tour_matching/native_evidence/README.md` (lines 95)
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/MATLAB_GOLF_MODEL_GUIDE.md` (lines 350, 350-351)
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/shared/compute_cost.m` (lines 216-229, 217, 220-229)
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/shared/extract_golf_joint_kinematics.m`
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/shared/plot_fit_quality_card.m`
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/shared/private/extract_sim_out.m` (lines 79)
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/model/mdl_reference/GolfSwing3D_Kinetic.mdl`
- `src/engines/simscape/_output.py` (lines 94-190)

## Problem

The motion-matching cost defaults to a `"total_work"` regulariser, and the guide says it "is already wired
in". The torque signals are looked up by exact name `<channel><suffix>` (for example `HipInputXTorque`).
The model logs torques under different names (`HipTorqueZInput`, …), so `sim_out.tau` is all-NaN for the
shipped model. `compute_cost` then silently substitutes `sum(theta.^2)` — a coefficient L2 penalty with
different units and scale — while the options, the result struct and the quality card still say
`total_work`. `simulate_with_coefficients.m` treats all-NaN `q/qd/tau` as non-fatal and logs only at
Verbose level.

On the Python side, `SimscapeOutput` validates shapes and time monotonicity but accepts NaN/Inf in every
kinematic and torque array (only `force_columns` are checked for finiteness).

## Evidence

`compute_cost.m:220-229`:

```matlab
    tau_available = isfield(sim_out, 'tau') && ...
                    ~isempty(sim_out.tau) && ...
                    any(isfinite(sim_out.tau(:)));
    switch lower(string(opts.regularizer))
        case "total_work"
            if tau_available
                val = compute_total_work(sim_out);
            else
                val = sum(theta .^ 2);   % coeff_l2 fallback
            end
```

`extract_sim_out.m:79` `suffix_tau = ["Torque", "Tau", "tau"];` and `:86`
`sim_out.tau(:, j) = local_pull_signal(simOut, jname, suffix_tau, time, 1);`; `local_pull_signal` builds
`char(base_name) + string(suffixes(s))` and looks that exact name up. In
`mdl_reference/GolfSwing3D_Kinetic.mdl`, `grep -c InputXTorque` → 0, `grep -c HipTorqueZInput` → 7.
The native fallback path (`extract_golf_joint_kinematics`) fills only `q`, `qd`, `qdd`. The code's own
comments say the same ("When tau/omega are all-NaN (joint signals not logged by the model)",
`compute_cost.m:217`). Caveat: the readable `.mdl` snapshot is described as stale in one respect by the
native-evidence README (line 95), so signal names must be confirmed against the loaded `.slx` in R2025b.

`MATLAB_GOLF_MODEL_GUIDE.md:350-351`: "The total-work regularizer is already wired in
(`opts.cost.regularizer = "total_work"`, `opts.cost.lambda = 1e-4`)."

Python (`../evidence/UD-F/repro_adapter.py.txt` E):

```
E. SimscapeOutput accepts non-finite kinematics/torques
constructed OK with all-NaN q/qd/qdd/tau and inf r_clubhead; tau finite? False
```

## Why It Is Wrong

`∫Σ|τ·ω| dt` (joules) and `Σθ²` (squared polynomial coefficients) are different penalties. With the same
`lambda = 1e-4` they weight the fit differently, and a fit reported as work-regularised is not. Two further
points if the lookup is ever repaired: `sim_out.omega = sim_out.qd` is an alias of joint-coordinate rates,
and the native path converts `q/qd` from degrees to radians, so `tau·omega` is a valid power only if `tau`
is the generalised torque conjugate to the same coordinate.

## Impact

Every motion-matching result on `GolfSwing3D_Kinetic` that claims the total-work regulariser was in fact
L2-regularised. Leaderboard entries and quality cards carry the wrong label. On the Python side an all-NaN
output passes the type's validation and reaches consumers as a successful simulation.

## Fix Specification

1. In `compute_cost.m::local_regularizer_term`, return a second output `kind_used` (`"total_work"` or
   `"coeff_l2_fallback"`), store it in `terms.regularizer_kind_used`, and emit one `warning` per fit
   (identifier `motion_matching:regularizerFallback`).
2. Propagate `regularizer_kind_used` into the result struct, the leaderboard row and
   `plot_fit_quality_card.m`.
3. Add an option `opts.allow_regularizer_fallback` (default `false`): when false and `tau` is unavailable,
   `error(...)`. Set it to `true` explicitly in the entry points that currently rely on the fallback.
4. Fix the lookup: build the torque signal list for `GolfSwing3D_Kinetic` from the real bus names
   (`<Joint>Logs` group, `…Torque<Axis>Input` or the actuator-torque signal), in the same way
   `extract_golf_joint_kinematics.m` does for kinematics. Confirm the names in R2025b.
   The repository's own audit says only 16 of the 27 efforts have a scalar `ActuatorTorque` log
   (`native_evidence/README.md:95`); until the other 11 are logged, `total_work` cannot be computed in
   full and step 3 must stay in force.
5. Correct `MATLAB_GOLF_MODEL_GUIDE.md:350` to describe the present behaviour until step 4 lands.
6. `_output.py::__post_init__`: reject non-finite values in `time`, `q`, `qd`, `r_butt`, `r_clubhead`,
   `v_butt`, `v_clubhead`, `quat_club`; allow NaN in `qdd`/`tau`/`omega` only when a new explicit field
   `unavailable_channels: frozenset[str]` names them.

Do not silently drop the regulariser term to zero instead.

## Tests to Add

- MATLAB: `compute_cost` with all-NaN `tau` and default options → error; with the opt-in flag →
  `terms.regularizer_kind_used == "coeff_l2_fallback"`.
- Python: `SimscapeOutput(...)` with NaN `q` raises `ValueError`.

## Acceptance Criteria

- [ ] No fit result can carry `regularizer = "total_work"` when the value was computed as `Σθ²`.
- [ ] Guide text matches behaviour.
- [ ] `SimscapeOutput` rejects non-finite kinematics.

## Size and Dependencies

M. Step 4 needs MATLAB R2025b to confirm signal names.

## Reproduction Scripts

- [`repro_adapter.py.txt`](../evidence/UD-F/repro_adapter.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
