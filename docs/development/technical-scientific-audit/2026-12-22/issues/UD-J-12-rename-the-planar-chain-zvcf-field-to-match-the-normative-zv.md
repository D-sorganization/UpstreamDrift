# UD-J-12: Rename the Planar-Chain "Zvcf" Field to Match the Normative ZVCF Contract

| Field                    | Value                                                                                                   |
| ------------------------ | ------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-J-12`                                                                                               |
| Severity                 | Low                                                                                                     |
| Category                 | docs-vs-code                                                                                            |
| Auditor Confidence       | Confirmed-Reproduced                                                                                    |
| Independent Verification | Not independently re-verified                                                                           |
| Domain                   | [UD-J](../domains/UD-J.md) — Estimation, Closed-Loop Null-Space Analysis, Perturbation and Optimisation |
| Suggested Issue Template | Bug                                                                                                     |
| Suggested Labels         | `bug`, `needs-triage`                                                                                   |
| Size                     | S                                                                                                       |
| Suggested Assignee       | Low-level agent                                                                                         |
| Wave                     | 3                                                                                                       |
| Depends On               | None                                                                                                    |
| Related                  | None                                                                                                    |
| Shares Files With        | None                                                                                                    |
| Owner Decision Needed    | No                                                                                                      |
| Prior Coverage           | referenced in code as issues #11553 and #14494 (owner decision recorded; this field was left behind)    |
| Baseline Commit          | `06eb3654b6e3`                                                                                          |

## Locations

- `SPEC.md` (lines 69-76)
- `src/shared/python/estimation/mosaic/planar_chain.py` (lines 222-226, 78-84)
- `tests/unit/engine_core/test_counterfactual_sign_convention.py` (lines 66)
- `tests/unit/motion_matching/test_zvcf_single_definition.py` (lines 3-6)

## Problem

SPEC §4 and AGENTS.md define ZVCF as the control component `M(q)⁻¹τ` and state that ZTCF + ZVCF equals the
total acceleration at a fixed state. `PlanarChain.drift_decomposition` returns a field named `zvcf` that is
the gravity-only zero-velocity drift `−M⁻¹g(q)`, with the class docstring "ZTCF = ZVCF + velocity part" — the
#11553 meaning that SPEC says was reversed.

## Evidence

`planar_chain.py:222-226`:

```python
        """Pointwise ZTCF/ZVCF accelerations: ``-M^{-1} h`` and ``-M^{-1} g``."""
        mass = self.mass_matrix(q, pi)
        ztcf = -_solve_batched(mass, self.bias(q, v, pi))
        zvcf = -_solve_batched(mass, self.bias(q, np.zeros_like(q), pi))
        return DriftDecomposition(ztcf=ztcf, zvcf=zvcf, velocity_part=ztcf - zvcf)
```

`../evidence/UD-J/run.sh.txt r10_zvcf.py`:

```
zvcf (code)                 : [-15.55617206  11.81720932]  <- equals -M^-1 g(q): True
SPEC sec.4 ZVCF = M^-1 tau  : [  69.16775334 -156.89737864]
ztcf + zvcf(code) - total   : [-84.7239254  168.71458796]  (SPEC requires 0)
ztcf + M^-1 tau  - total    : [0. 0.]
```

The repository records the residue: `test_zvcf_single_definition.py:3-6` — "ZVCF is the control component
`M(q)^-1 tau` (owner decision, #14494) ... the planar oracle's `drift_decomposition` still reports it as
`zvcf`."

## Why It Is Wrong

One name with two meanings in the same code base; this one is in the reference oracle used to validate other
implementations. The value is correct for what it computes; the label contradicts the normative contract.

## Impact

A consumer of `DriftDecomposition.zvcf` that follows SPEC §4 gets a different quantity (sign and magnitude
differ: −15.6 against +69.2 rad/s² in the example). Current consumers are tests only.

## Fix Specification

1. In `DriftDecomposition` rename `zvcf` to `zero_velocity_zero_torque` (the name already used by
   `simulation_backends.ztcf_zvcf.zero_velocity_zero_torque_acceleration`); change the docstring to
   "ZTCF = zero-velocity zero-torque acceleration + velocity part".
2. Keep a read-only property `zvcf` that emits `DeprecationWarning("not the SPEC section 4 ZVCF; use
zero_velocity_zero_torque")` for one release.
3. Update `tests/unit/motion_matching/test_zvcf_single_definition.py` and
   `tests/unit/engine_core/test_counterfactual_sign_convention.py:66` to the new name and delete the "still
   reports it as zvcf" sentence.
4. Do not add a control-component method to `PlanarChain` in this PR.

## Tests to Add

`tests/unit/estimation/mosaic/test_planar_chain.py::test_drift_decomposition_names`: the new field equals
`−M⁻¹ Y(q,0,0)π`; accessing `.zvcf` warns.

## Acceptance Criteria

- [ ] No attribute named `zvcf` in `src/` holds a quantity other than `M⁻¹τ` without a deprecation warning.
- [ ] `grep -rn "\.zvcf" src/shared/python/estimation` returns only the deprecated property.

## Size and Dependencies

S. Independent.

## Reproduction Scripts

- [`run.sh.txt`](../evidence/UD-J/run.sh.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
