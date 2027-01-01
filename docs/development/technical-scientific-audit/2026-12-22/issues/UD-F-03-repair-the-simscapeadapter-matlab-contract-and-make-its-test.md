# UD-F-03: Repair the SimscapeAdapter MATLAB Contract and Make Its Tests Able to Fail

| Field                    | Value                                                                           |
| ------------------------ | ------------------------------------------------------------------------------- |
| Audit ID                 | `UD-F-03`                                                                       |
| Severity                 | High                                                                            |
| Category                 | implementation-bug                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                            |
| Independent Verification | Confirmed by independent verifier                                               |
| Domain                   | [UD-F](../domains/UD-F.md) — Simscape Multibody Models and MATLAB Analysis Code |
| Suggested Issue Template | Bug                                                                             |
| Suggested Labels         | `bug`, `needs-triage`                                                           |
| Size                     | M                                                                               |
| Suggested Assignee       | Low-level agent                                                                 |
| Wave                     | 1                                                                               |
| Depends On               | None                                                                            |
| Related                  | None                                                                            |
| Shares Files With        | `UD-F-05`, `UD-F-06`, `UD-F-07`                                                 |
| Owner Decision Needed    | No                                                                              |
| Prior Coverage           | none (code comments reference issues #4006, #4007, #4008)                       |
| Baseline Commit          | `06eb3654b6e3`                                                                  |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Built a stand-in MATLAB engine that returns the fields the `.m` source defines and ran the adapter's load against it. The MATLAB function returns `joint_names`, `joint_coeffs` and `total_params`; the adapter reads `JointNames` and `NumJoints`, so loading raises an error. Only the model directory is put on the MATLAB path, so on a real host the call would probably fail even earlier, as an undefined function. `PolynomialInputs` does not occur in any `.m` file. The unit test passes because it mocks the invented field names. The failure is loud, not silent, but the 3D MATLAB engine loads its default model through this adapter, so it cannot load on a MATLAB host. MATLAB itself was not available.

## Locations

- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/option4_python_bridge/simscape_adapter.py`
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/motion_matching/shared/simulate_with_coefficients.m` (lines 1)
- `src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab/src/functions/dataset_generator/getPolynomialParameterInfo.m` (lines 1)
- `src/engines/simscape/_simscape_io.py` (lines 36)
- `src/engines/simscape/adapter.py` (lines 349, 386-388)
- `tests/engines/simscape/test_adapter.py` (lines 626-650, 630-631)
- `tests/integration/simscape/test_adapter_simulate.py` (lines 51-59)

## Problem

On a machine that has MATLAB, the adapter's three MATLAB calls do not match the MATLAB functions in this
repository:

1. It reads `info["JointNames"]` and `info["NumJoints"]`; the MATLAB function returns `joint_names`,
   `joint_coeffs`, `total_params`.
2. It adds only the model directory to the MATLAB path; `getPolynomialParameterInfo.m` lives in
   `src/functions/dataset_generator/` and `simulate_with_coefficients.m` in `motion_matching/shared/`.
3. It calls `simulate_with_coefficients(sim_input)` with a `Simulink.SimulationInput`; the MATLAB signature
   is `simulate_with_coefficients(theta, opts)` with `theta (:,1) double`. The coefficients are put in a
   workspace variable `PolynomialInputs` that no MATLAB file reads.

The unit test for the MATLAB branch mocks the wrong struct, and the MATLAB-gated integration test defaults
to a model path that does not exist and repeats the wrong call.

## Evidence

`src/engines/simscape/adapter.py:386-388`:

```python
        try:
            names_raw = info["JointNames"]
            num_joints = int(info["NumJoints"])
```

`tests/engines/simscape/test_adapter.py:630-631` mocks `{"JointNames": ["Hip","Spine"], "NumJoints": 2}`.
`grep -rn "JointNames\|NumJoints"` over the repository finds only `adapter.py` and that test.
`grep -rn "PolynomialInputs\b" --include=*.m` over the slice returns 0 lines.

`tests/integration/simscape/test_adapter_simulate.py:51-59` builds
`…/Simscape_Multibody_Models/3D_Golf_Model/GolfSwing3D_Kinetic.slx`; the file is at
`…/3D_Golf_Model/matlab/src/model/GolfSwing3D_Kinetic.slx`.

Reproduction (`../evidence/UD-F/repro_adapter.py.txt` B, `../evidence/UD-F/repro_adapter2.py.txt` C):

```
B. live-MATLAB metadata path against the real struct shape
load_from_path raised: SimscapeSimulationError -> Simulation error: unexpected getPolynomialParameterInfo struct: 'JointNames'
engine calls so far: ['addpath:…/3D_Golf_Model/matlab/src/model', 'load_system']
C. simulate_with_coefficients: what reaches MATLAB?
   engine call: ('eval', 'str')
   engine call: ('setVariable', 'PolynomialInputs', 'value=matlab.double(189,)')
   engine call: ('simulate_with_coefficients', 'arg1 type=dict', 'n_extra_args=0')
   MATLAB signature (simulate_with_coefficients.m): simulate_with_coefficients(theta (:,1) double, opts)
```

(`arg1 type=dict` is the fake engine's stand-in for the `SimulationInput` handle.)

## Why It Is Wrong

The sibling bridge in the MATLAB tree shows the working contract:
`option4_python_bridge/simscape_adapter.py:274` calls `eng.simulate_with_coefficients(theta_m, nargout=1)`
with a column vector, and `:416-418` reads `info["total_params"]` / `info["joint_names"]`.

## Impact

`load_from_path` raises on any MATLAB host, so the engine registered as `simscape_3d` cannot load its own
model. The tests give false assurance: the unit test passes against an invented contract, and the
integration test is skipped without MATLAB and would fail at fixture time with it.

## Fix Specification

1. `adapter.py::_fetch_joint_metadata`: read `info["joint_names"]`; compute `dof = len(joint_names)`;
   cross-check `int(info["total_params"]) == 7 * dof` and raise `SimscapeSimulationError` on mismatch.
2. `adapter.py::_load_matlab_model`: add the directories that hold the two MATLAB functions, resolved from
   the model path (`<matlab>/src/functions/dataset_generator` and `<matlab>/motion_matching/shared`), or
   accept them as a constructor argument. Fix the docstring that calls the file a "sibling".
3. `adapter.py::_simulate_uncached`: pass `matlab.double(coeffs.reshape(-1,1).tolist())` as `theta` and a
   MATLAB struct for `opts`; delete `build_simulation_input` and `_COEFFS_WORKSPACE_VAR` from
   `_simscape_io.py` (dead once this is done). Reuse the marshalling in
   `option4_python_bridge/simscape_adapter.py` rather than duplicating it — move it to one shared module.
4. `test_adapter.py:626-650`: change the mock to return exactly the three real field names, and add a test
   that a struct with the old names raises.
5. `test_adapter_simulate.py`: fix the default model path and call
   `eng.simulate_with_coefficients(theta, nargout=1)`.
6. Add a contract test (no MATLAB) that parses `getPolynomialParameterInfo.m` and
   `simulate_with_coefficients.m` with a regex for the returned field names / `arguments` block and asserts
   the Python constants match.

Do not keep both field-name spellings "for compatibility"; nothing produces the old one.

## Tests to Add

- Items 4–6 above. The contract test must fail on the current code.

## Acceptance Criteria

- [ ] A fake engine returning `{joint_names, joint_coeffs, total_params}` lets `load_from_path` succeed with `dof == 27`.
- [ ] The engine receives a column `matlab.double` as argument 1 of `simulate_with_coefficients`.
- [ ] No reference to `PolynomialInputs`, `JointNames`, `NumJoints` remains.
- [ ] Integration test's default path exists in the checkout (asserted without MATLAB).

## Size and Dependencies

M. Independent of the MATLAB-side findings.

## Reproduction Scripts

- [`repro_adapter.py.txt`](../evidence/UD-F/repro_adapter.py.txt)
- [`repro_adapter2.py.txt`](../evidence/UD-F/repro_adapter2.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
