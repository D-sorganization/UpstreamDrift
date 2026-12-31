# UD-Q-01: Reconcile the ZVCF Definition Across the Terminology Contract, Paper Chapters and SPEC

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-Q-01`                                                                                                            |
| Severity                 | Medium                                                                                                               |
| Category                 | docs-vs-code                                                                                                         |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                 |
| Independent Verification | Confirmed by independent verifier                                                                                    |
| Domain                   | [UD-Q](../domains/UD-Q.md) — Scientific Governance: Design Manual, SPEC, Ledgers and Validation Evidence Versus Code |
| Suggested Issue Template | Bug                                                                                                                  |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                |
| Size                     | M                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 2                                                                                                                    |
| Depends On               | `UD-Q-03`                                                                                                            |
| Related                  | None                                                                                                                 |
| Shares Files With        | None                                                                                                                 |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | New. The 2026-10-16 review verified `ztcf_zvcf.py` but did not compare it with the paper or                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

SPEC §4, accepted ADR-0062 (`zvcf/2`), AffineDrift `NOTATION.md` and the code agree that ZVCF is the control component, and these govern. The terminology contract, chapters 1, 3c and 4, and the hand-path contract still define it with control zeroed; chapter 3b gives a third meaning. On my own two-link model the code returns M⁻¹τ = [1.90, −2.22] and the chapter 4 equation gives [−7.64, 12.04].

**Two consequences are overstated.** The test does not reject SPEC's wording: the SPEC paragraph contains none of its forbidden phrases, only "ZVCF is the pure control" is barred. I also found no paper script that reads the `zvcf_acceleration` array; the ground-reaction study computes its own series using the paper's definition, so its numbers match its text. This is misleading documentation, hence Medium.

**Fix gap:** also rename the `zvcf` fields and labels in `double_pendulum_attribution.py`, `run_grf_drift_study.py` and `run_hand_path_attribution_study.py`.

## Locations

- `SPEC.md` (lines 71-73)
- `docs/research/proximal_distal_energy_transfer/CONTROL_AFFINE_TERMINOLOGY_CONTRACT.md` (lines 38-43)
- `docs/research/proximal_distal_energy_transfer/HAND_PATH_ATTRIBUTION_CONTRACT.md` (lines 120-124)
- `docs/research/proximal_distal_energy_transfer/chapters/_ch01_introduction.qmd` (lines 59-62)
- `docs/research/proximal_distal_energy_transfer/chapters/_ch03b_hand_path_attribution.qmd` (lines 78-81, 78-84)
- `docs/research/proximal_distal_energy_transfer/chapters/_ch03c_ground_reaction_drift.qmd` (lines 126-133)
- `docs/research/proximal_distal_energy_transfer/chapters/_ch04_counterfactuals.qmd` (lines 93-97)
- `src/shared/python/simulation_backends/ztcf_zvcf.py` (lines 121)
- `tests/analytical/test_engine_zvcf_jacobian_parity.py` (lines 1-8)
- `tests/docs/test_ztcf_zvcf_documentation_contract.py` (lines 11-20)
- `tests/research/test_control_affine_terminology_contract.py` (lines 34-41)

## Problem

The repository reversed the ZVCF naming twice (#11553, then #14494). SPEC §4, the code and the AffineDrift notation
authority now agree that ZVCF is the control component. The document that calls itself "the UpstreamDrift
implementation profile" of that authority, and the paper built on it, still carry the #11553 meaning. A
`scientific`-marked test protects the old meaning by forbidding the new wording.

## Evidence

SPEC §4 (`SPEC.md:71-73`):

```text
**ZVCF is the control component**: evaluate `M(q)^{-1} τ` with velocity and gravity terms zeroed.
```

Terminology contract (`CONTROL_AFFINE_TERMINOLOGY_CONTRACT.md:38-43`, `:62-64`):

```text
The **zero-velocity counterfactual (ZVCF)** is the instantaneous acceleration
or constrained reaction at fixed configuration and internal state with both
generalized velocity and `u` set to zero.
...
Analysis schema `3.0.0` assigns `zvcf_acceleration` the canonical zero-control
meaning and preserves the prior result as
`zero_velocity_control_preserved_acceleration`.
```

Paper chapter (`_ch04_counterfactuals.qmd:93-97`, `:108-111`, `:130-133`):

```text
\ddot q_{\mathrm{ZVCF}}
  \;=\; M(q)^{-1}\,\bigl(-b(q,\mathbf{0})\bigr)
  \;=\; M(q)^{-1}\,\bigl(-g(q)\bigr),
...
declared applied control are both zero?"* It is not the pure control
contribution.
...
([`simulation_backends/ztcf_zvcf.py`](...))
evaluates @eq-ztcf and @eq-zvcf at each sample of an already-measured
```

The test that enforces the old meaning (`test_control_affine_terminology_contract.py:34-41`):

```python
    forbidden = (
        "ZVCF preserves the applied control",
        "ZVCF preserves applied control",
        "same configuration and applied inputs with velocity set to zero",
        "ZVCF is the pure control",
    )
    for phrase in forbidden:
        assert phrase.casefold() not in combined.casefold()
```

The paper also disagrees with itself. Chapter 3b (`_ch03b_hand_path_attribution.qmd:78-81`) gives the
control-preserved meaning, which the contract says is "never abbreviated ZVCF":

```text
The **ZVCF** is a different counterfactual: velocities are set to zero while
the configuration and the declared commands are retained. Velocity-dependent
terms disappear, but gravity, configuration-dependent stiffness, and the
direct command generally remain. ZVCF is therefore not another name for the
```

The forbidden-phrase test passes on that paragraph because it words the retired meaning differently.

The AffineDrift authority the contract claims to profile (`<checkouts>/AffineDrift/NOTATION.md:111`, `:119`):
"**Canonical ZVCF is `zvcf/2`.**" and "$a_{\mathrm{ZVCF}} = M(q)^{-1} B(q)\tau$".

Reproduction (`../evidence/UD-Q/repro_zvcf_paper_vs_code.py.txt`, double pendulum, `q=(0.6,−0.3)`, `tau=(5.0,1.5)`):

```text
paper  eq-zvcf  M^-1(-g(q))        : [-7.63876645 12.03829553]
code   zvcf_acceleration(q, tau)   : [ 1.90097863 -2.21705289]
       M^-1 tau                    : [ 1.90097863 -2.21705289]
code   zero_velocity_zero_torque   : [-7.63876645 12.03829553]
```

The calculation registry binds "Pointwise ZVCF Control Acceleration" to this contract as its `manual_chapter`
(`calculation-registry.json:438-442`), so the registered chapter defines the opposite quantity from the registered
implementation.

Refutation attempt: the contract might have been superseded by a later section. It was not; lines 68–80 add a
constrained formulation and do not touch lines 38–43. The schema sentence is also stale: the code is at `4.0.0`
(`ztcf_zvcf.py:121`), and `test_schema_v3_keeps_…` asserts `"4.0.0"`.

## Why It Is Wrong

The repository defines one symbol as three different vectors across its normative documents. For the control-affine split
`ẋ = f(x) + G(x)u`, SPEC §4 assigns ZVCF to `G(x)u`. The contract and paper assign it to `−M⁻¹g(q)`, a
velocity-free part of `f(x)`. Chapter 3b assigns it to `M⁻¹(τ − b(q,0))`. The paper then cites an evaluator whose
`zvcf_acceleration` array holds `M⁻¹τ`.

## Impact

- Any paper figure or number produced from a `zvcf_acceleration` array written under schema 4.0.0 is the control
  component, while the paper text interprets it as a gravity-only baseline. The attribution is wrong in sign and
  magnitude (see the two vectors above).
- A contributor who writes the SPEC wording into a paper chapter fails a `scientific` test. A contributor who
  follows the contract writes the retired meaning.
- The design-manual registry certifies a calculation against a chapter that contradicts it.

## Fix Specification

1. Treat SPEC §4 and AffineDrift `NOTATION.md` `zvcf/2` as the decision. Do not reopen it.
2. In `CONTROL_AFFINE_TERMINOLOGY_CONTRACT.md` replace lines 38–43 with: ZVCF is the control component at a fixed
   state, `M(q)⁻¹B(q)τ` (constrained plants: `H B τ`); the evaluation with velocity and control both zero is the
   **zero-velocity baseline** (`zvbl/1`, code name `zero_velocity_zero_torque_acceleration`); the control-preserved
   evaluation keeps its current name.
3. Replace lines 62–66 with the schema-4.0.0 mapping: `zvcf_acceleration` = control component;
   `zero_velocity_zero_torque_acceleration` = baseline; `zero_velocity_control_preserved_acceleration` unchanged.
   State that arrays from schema < 4.0.0 must be regenerated or relabelled.
4. In `_ch04_counterfactuals.qmd` rewrite `@eq-zvcf` (lines 93–97) as `M(q)⁻¹τ` and rewrite lines 99–111. Keep the
   gravity-only expression as a separately named baseline equation. Apply the same change to
   `_ch01_introduction.qmd:59-62`, `_ch03b_hand_path_attribution.qmd:78-84` (rename that quantity to the
   control-preserved evaluation), `_ch03c_ground_reaction_drift.qmd:126-133` (`λ_ZVCF = λ_0 + λ_e` is the
   zero-velocity baseline reaction) and `HAND_PATH_ATTRIBUTION_CONTRACT.md:120-124`.
5. For every paper figure, table and quoted number that uses a ZVCF series, open the source HDF5, read
   `attrs["schema_version"]`, and regenerate anything below `4.0.0`. Record the list of regenerated artefacts in the PR.
6. In `tests/research/test_control_affine_terminology_contract.py` remove `"ZVCF is the pure control"` from
   `forbidden`. Add forbidden phrases for the retired meaning (for example `"both generalized velocity and"` within
   the ZVCF definition sentence, and `"It is not the pure control"`). Rename `test_schema_v3_…` to `test_schema_v4_…`.
7. In `tests/analytical/test_engine_zvcf_jacobian_parity.py:1-8` replace "Canonical ZVCF" and "ratified terminology
   contract" with wording that names the deprecated `compute_zvcf(q)` gravity-only shim.
8. Add the terminology contract and the five paper files to `DOCUMENTS` in
   `tests/docs/test_ztcf_zvcf_documentation_contract.py:11-20`, which today lists SPEC, AGENTS and six engine
   documents and no research file.
9. Move the registry `manual_chapter` for both ZTCF/ZVCF entries to a QMD chapter under `manuals/upstreamdrift`
   (see UD-Q-03).

## Tests to Add

- A test that evaluates `zvcf_acceleration(provider, q, tau)` on the two-link fixture and asserts it equals
  `solve(M, tau)` and differs from `solve(M, -bias(q, 0))`, with a docstring that cites `@eq-zvcf`.
- A text test that fails if any file in `docs/research/proximal_distal_energy_transfer/` defines ZVCF with control
  set to zero.

## Acceptance Criteria

- [ ] `grep -rn "both generalized velocity and" docs/research/proximal_distal_energy_transfer` returns no ZVCF definition.
- [ ] `tests/research/test_control_affine_terminology_contract.py` and
      `tests/docs/test_ztcf_zvcf_documentation_contract.py` pass with the paper files included.
- [ ] `@eq-zvcf` in `_ch04_counterfactuals.qmd` reads `M(q)⁻¹τ`.
- [ ] The PR lists each paper artefact that was regenerated or confirmed at schema 4.0.0.

## Size and Dependencies

M. Step 9 depends on UD-Q-03. Step 5 needs the paper's data files, which were not examined here.

---

## Reproduction Scripts

- [`repro_zvcf_paper_vs_code.py.txt`](../evidence/UD-Q/repro_zvcf_paper_vs_code.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
