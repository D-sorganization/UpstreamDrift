# UD-F-05: Stop Reporting Invented Joint Metadata and Zero State When MATLAB Is Absent

| Field                    | Value                                                                              |
| ------------------------ | ---------------------------------------------------------------------------------- |
| Audit ID                 | `UD-F-05`                                                                          |
| Severity                 | Medium                                                                             |
| Category                 | validation-gap                                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                               |
| Independent Verification | Confirmed by independent verifier                                                  |
| Domain                   | [UD-F](../domains/UD-F.md) — Simscape Multibody Models and MATLAB Analysis Code    |
| Suggested Issue Template | Bug                                                                                |
| Suggested Labels         | `bug`, `needs-triage`                                                              |
| Size                     | M                                                                                  |
| Suggested Assignee       | Low-level agent                                                                    |
| Wave                     | 2                                                                                  |
| Depends On               | None                                                                               |
| Related                  | `UD-F-03`                                                                          |
| Shares Files With        | `UD-F-03`, `UD-F-06`, `UD-F-07`, `UD-F-10`, `UD-F-11`                              |
| Owner Decision Needed    | No                                                                                 |
| Prior Coverage           | referenced in code as issue #4006 (the list is labelled "placeholder until #4006") |
| Baseline Commit          | `06eb3654b6e3`                                                                     |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Loaded the MATLAB engine through the engine manager with MATLAB absent. The switch reports success and status `LOADED`, with 16 invented joint names and an all-zero state; the committed model inputs hold 27 polynomial channels. The manager lists the engine as available while the separate probe reports it not installed, and the API's engine list takes its availability from that status. Severity is lowered because the placeholder is contained: every capability is reported as `NONE`, `step()` raises a not-installed error, and the zero state is documented and tested as a skeleton. No simulation result is produced from it. The claims about behaviour with MATLAB present are right by reading but cannot currently occur, because loading fails first (UD-F-03).

## Locations

- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/MATLAB_GOLF_MODEL_GUIDE.md` (lines 98)
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/option4_python_bridge/TESTING.md`
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/shared/fit_swing_surrogate.m` (lines 139)
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/functions/dataset_generator/getPolynomialParameterInfo.m`
- `src/engines/simscape/adapter.py` (lines 517-521, 83, 83-103)

## Problem

With no MATLAB engine the adapter still loads the model and answers queries:

- `dof` is 16 and the joint names are a hard-coded list that includes `Neck`, `LHand`, `RHand`,
  `LForearm`. The model's parameter file defines 27 seven-coefficient input channels and has none of those
  names. Three numbers are in circulation: 16 (adapter), 23 (guide), 27 (parameter file and
  `fit_swing_surrogate.m`).
- `get_state()` returns zeros for `q` and `v`; `save_checkpoint` stores them.

With MATLAB, two more behaviours are not what the method names promise:

- `get_state()` evaluates `Simulink.BlockDiagram.getInitialState`, i.e. the initial state, never the
  current one.
- `step(dt)` sets `StopTime = _sim_time + dt` and calls `sim(model)`, which restarts from `t = 0` every
  call, and the vector stored by `set_control(u)` is never sent to the model.

## Evidence

`src/engines/simscape/adapter.py:517-521`:

```python
        if self._engine is None:
            return (
                np.zeros(self._dof, dtype=np.float64),
                np.zeros(self._dof, dtype=np.float64),
            )
```

`adapter.py:83` cites "`option4_python_bridge/TESTING.md` line 409" as confirmation of the 16 joints; the
same document says `n_joints = 16  # placeholder; query model in real impl`.

Reproduction (`../evidence/UD-F/repro_adapter.py.txt` A; `../evidence/UD-F/polyinfo.py.txt` for the 27):

```
is_matlab_available(): False
adapter.dof = 16 | real 7-coefficient channels in PolynomialInputValues.mat = 27
adapter joint names: ['Hip', 'Spine', 'Torso', 'LScap', 'LShoulder', 'LElbow', 'LForearm', 'LWrist', 'RScap', 'RShoulder', 'RElbow', 'RForearm', 'RWrist', 'Neck', 'LHand', 'RHand']
names not present in the model's channel list (prefix match): ['LShoulder', 'LElbow', 'LForearm', 'LWrist', 'RShoulder', 'RElbow', 'RForearm', 'RWrist', 'Neck', 'LHand', 'RHand']
get_state() with no engine -> q all zero: True v all zero: True shape (16,)
```

The 27 channels (from the committed MAT file) are `HipInputX/Y/Z`, `TranslationInputX/Y/Z`,
`SpineInputX/Y`, `TorsoInput`, `LScapInputX/Y`, `RScapInputX/Y`, `LSInputX/Y/Z`, `RSInputX/Y/Z`,
`LEInput`, `REInput`, `LFInput`, `RFInput`, `LWInputX/Y`, `RWInputX/Y`.

## Why It Is Wrong

A zero vector of length 16 is indistinguishable from a real state to a caller, and `7 × 16 = 112`
coefficients is not a valid `theta` for a model that needs `7 × 27 = 189`. The rest of the adapter is
careful to raise `SimscapeUnsupportedOperationError("deferred to #4006")`; these paths are the exception.

## Impact

Any consumer that enumerates engines (registries, cross-engine comparisons, checkpointing) receives
plausible-looking but invented Simscape metadata and state. A `theta` sized from `adapter.dof` is rejected
by MATLAB or silently mis-shaped.

## Fix Specification

1. Delete `_GOLFSWING3D_JOINT_NAMES`. In skeleton mode read the channel names from the sibling
   `PolynomialInputValues.mat` with `scipy.io.loadmat`, applying the same grouping rule as
   `getPolynomialParameterInfo.m` (base name = variable name minus trailing coefficient letter; keep bases
   with all of A–G). `../evidence/UD-F/polyinfo.py.txt` is a 20-line reference implementation.
2. `get_state()`: when `_engine is None`, raise `SimscapeNotInstalledError`; do not return zeros. Make
   `save_checkpoint` propagate that error.
3. `get_state()` with an engine: either read the logged final state of the last `sim` (`SaveFinalState` /
   `xFinal`) or raise `SimscapeUnsupportedOperationError("deferred to #4006")`. Do not label the initial
   state as current.
4. `step()`: raise `SimscapeUnsupportedOperationError` until it uses `SaveFinalState`/`LoadInitialState`
   (or a `Simulink.SimulationInput` with an initial operating point) to continue from the previous step
   and applies `_control`. Remove `set_control` storage or make it raise as well.
5. Correct `MATLAB_GOLF_MODEL_GUIDE.md:98` (`N=23`) to the value derived from the parameter file, and state
   how it is derived.

Do not replace the 16-name list with a 27-name list typed by hand.

## Tests to Add

- `test_skeleton_joint_names_match_parameter_file`: names equal the 27 derived from the MAT file.
- `test_get_state_without_engine_raises`.
- `test_step_does_not_claim_progress_without_state_carryover` (fake engine; expects the unsupported error).

## Acceptance Criteria

- [ ] No hard-coded joint list in `adapter.py`.
- [ ] `get_state()` never returns a fabricated array.
- [ ] `dof == 27` for `GolfSwing3D_Kinetic` in skeleton mode.
- [ ] Guide, adapter and fitter agree on the joint count.

## Size and Dependencies

M. Do together with UD-F-03 (same file, same tests).

## Reproduction Scripts

- [`polyinfo.py.txt`](../evidence/UD-F/polyinfo.py.txt)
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
