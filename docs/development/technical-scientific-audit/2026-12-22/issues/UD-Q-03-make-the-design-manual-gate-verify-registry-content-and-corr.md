# UD-Q-03: Make the Design-Manual Gate Verify Registry Content, and Correct the Mis-Bound Entries

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-Q-03`                                                                                                            |
| Severity                 | Medium                                                                                                               |
| Category                 | governance                                                                                                           |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                 |
| Independent Verification | Confirmed by independent verifier                                                                                    |
| Domain                   | [UD-Q](../domains/UD-Q.md) — Scientific Governance: Design Manual, SPEC, Ledgers and Validation Evidence Versus Code |
| Suggested Issue Template | Bug                                                                                                                  |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                |
| Size                     | M                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 2                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | `UD-Q-01`, `UD-Q-10`                                                                                                 |
| Shares Files With        | None                                                                                                                 |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | Extends F-UD-014 (gate passed with zero calculations). Six calculations are now registered;                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

I mutated the registry in memory. The gate accepted nonexistent chapters, code paths and symbols; a non-AffineDrift URL containing the text `affinedrift.com`; free-text evidence classes; empty implementation lists; and `approved` status with every calculation still provisional. It rejected only an empty chapter string. Of six entries, only two chapters name their registered code file, and both ZTCF/ZVCF entries point outside the manual.

**Why Medium:** the function says it validates only the registry envelope. Publication is separately hard-coded as blocked, and a unit test pins the status to `inventory-partial`, so the fabricated approval would fail CI. The registry already declares itself partial.

**Corrections:** the text says two of six entries have drifted, but its table lists five. Chapter 10 has no mass matrix, as stated, but it does use `M` for moment and `f` as the foot index. The proposed file-name check would reject four current entries until they are rebound.

## Locations

- `manuals/upstreamdrift/chapters/00-governance.qmd` (lines 26-29)
- `scripts/check_design_manual_governance.py` (lines 259-276)
- `src/shared/python/physics/swing_ball_flight_pipeline.py`
- `src/tools/impact_parameters_panel/gui.py`
- `tests/scripts/test_design_manual_governance_contract.py`
- `tests/unit/impact_parameters/test_extract.py`

## Problem

`python3 -m scripts.check_design_manual_governance` is the gate that `CLAUDE.md`, `AGENTS.md` and the industrial
readiness ledger (`separate-authorities` criterion) name as the scientific-qualification pathway. For calculations
it checks only that each field is a non-empty string and that the theory URL contains the substring
`affinedrift.com`.

## Evidence

The whole calculation check (`check_design_manual_governance.py:259-276`):

```python
def _verify_calculations(calculations: list[object]) -> None:
    parsed: list[dict[str, object]] = []
    for calculation in calculations:
        item = _object(calculation, "registry calculation", _CALCULATION_FIELDS)
        for field, value in item.items():
            if field in {"implementation_paths", "notation_symbol_ids"}:
                entries = _array(value, f"calculation {field}")
                for entry in entries:
                    _text(entry, f"calculation {field} entry")
                continue
            _text(value, f"calculation {field}")
        theory = item["affinedrift_theory_url"]
        if not isinstance(theory, str) or "affinedrift.com" not in theory:
```

`_CALCULATION_FIELDS` (`:241-250`) has no test field, so a registered calculation cites no test at all.

Reproduction (`../evidence/UD-Q/repro_governance_gate.py.txt`, in-memory copies of the committed registry):

```text
PASS  (6 calculations)  <- registry as committed
PASS  (6 calculations)  <- every chapter, implementation path, symbol and theory URL replaced by nonexistent values
PASS  (6 calculations)  <- release_status=approved, blockers emptied, inventory_commit=000..0, all six calcs still evidence_class=provisional
PASS  (1 calculations)  <- approved registry with one fabricated calculation and a non-AffineDrift URL containing the substring
```

Entries that are already wrong and that the gate accepts:

| Registry entry                                                                  | Registered binding                                                                  | What the chapter or tree actually says                                                                                                                                             |
| ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `UP-CALC-impact-parameters` (`:471-485`)                                        | `src/tools/impact_parameters_panel/gui.py`, `physics/swing_ball_flight_pipeline.py` | chapter 12's Implementation table names `src/shared/python/impact_parameters/{target_frame,clubhead_series,extract,tools_gateway}.py`; a GUI file is registered as the calculation |
| `UP-CALC-rigid-contact-reduction` "Rigid Contact Wrench Reduction" (`:488-501`) | chapter 58 and `opensim/.../native_contact_policy.py`                               | chapter 58 is a contact _source-closure admission_ ("does not … qualify contact parameters", lines 3–9); the file is a declaration policy, not a wrench reduction                  |
| both ZTCF/ZVCF entries (`:425`, `:442`)                                         | `docs/research/…/CONTROL_AFFINE_TERMINOLOGY_CONTRACT.md`                            | `00-governance.qmd:26-29`: "Only QMD under `manuals/upstreamdrift` is editable manual source"; the cited file also defines ZVCF the other way (UD-Q-01)                            |
| `UP-CALC-ground-reaction-breakdown` (`:463-467`)                                | symbols `M`, `g`, `f`                                                               | chapter 10 contains no mass matrix; the symbol ids are arbitrary                                                                                                                   |

Refutation attempt: another test might check paths. `test_design_manual_governance_contract.py` asserts only
`>= 5` calculations, the status string and five required ids. No test opens a registered path.

## Why It Is Wrong

The gate's stated purpose is that "missing inventory, freshness, provenance, page review, or approval keeps release
blocked" (`AGENTS.md`). A gate that passes with every path replaced by a nonexistent one provides none of those. It
also allows `approved` while every calculation is `provisional`.

## Impact

A green gate is cited as scientific-governance evidence. Registry drift (renamed modules, wrong chapters, retired
definitions) is invisible, and two of six entries have already drifted.

## Fix Specification

1. In `_verify_calculations`, take the repository root and add these checks per entry:
   - `manual_chapter` is a normalised relative path under the policy's canonical source path, ends in `.qmd`, and exists.
   - every `implementation_paths` entry exists and is a `.py`, `.m` or `.rs` file under `src/` or `rust_core/`;
     reject paths ending in `gui.py` or under `src/tools/*/gui*`.
   - every `implementation_paths` basename, or a symbol named in a new `implementation_symbols` field, appears in the
     chapter text.
   - `affinedrift_theory_url` parses with `urllib.parse` and its hostname is exactly `affinedrift.com` or ends in
     `.affinedrift.com`.
   - `evidence_class` is one of a closed set (`provisional`, `verified-unapproved`, `approved`).
2. Add a required `test_paths` array to `_CALCULATION_FIELDS`. Each path must exist under `tests/` and contain at
   least one `def test_`. Populate it for the six entries (for example `tests/unit/impact_parameters/test_extract.py`).
3. In `verify_calculation_registry`, the `approved` branch must also require every calculation to have
   `evidence_class == "approved"`.
4. Resolve `notation_symbol_ids` against the chapter: each id must appear as a math symbol in the chapter text, or
   remove the field's arbitrary values until a symbol table exists.
5. Correct the registry: bind `UP-CALC-impact-parameters` to the four `impact_parameters` modules; either retitle
   `UP-CALC-rigid-contact-reduction` to "Native Contact Source Closure" or bind it to a chapter and module that
   reduce a contact wrench; move the ZTCF/ZVCF entries to a new QMD chapter under `manuals/upstreamdrift/chapters/`.
6. Keep `release_status` at `inventory-partial`.

## Tests to Add

- One parametrised test per mutation in `../evidence/UD-Q/repro_governance_gate.py.txt`, each expecting `DesignManualGovernanceError`.
- A test that the committed registry passes the stricter gate.

## Acceptance Criteria

- [ ] All four mutated registries in `../evidence/UD-Q/repro_governance_gate.py.txt` fail.
- [ ] `python3 -m scripts.check_design_manual_governance` passes on the corrected registry.
- [ ] No registry `manual_chapter` lies outside `manuals/upstreamdrift`.
- [ ] Every registry entry names at least one existing test file.

## Size and Dependencies

M. The shared schema is owned by `Engineering-Design-Manuals`; adding `test_paths` may need a coordinated schema
change there. UD-Q-01 step 9 and UD-Q-10 depend on this.

---

## Reproduction Scripts

- [`repro_governance_gate.py.txt`](../evidence/UD-Q/repro_governance_gate.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
