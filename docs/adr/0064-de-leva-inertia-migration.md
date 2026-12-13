# ADR-0064: de Leva Inertia Migration and Legacy Simscape Quarantine

- Status: Accepted for the Migration Plan; Numerical Migration Pending
- Date: 2026-12-12
- Decision Authority: Owner-approved panel `th_260bb18ea1dd`, as recorded in #16612
- Related Issues: #16612, #16539, #16527, #13010

## Context

`shared/models/golf_humanoid_inertia.yaml` contains historical Simscape
cylinder/strut inertias, not de Leva segment parameters. Its logged whole-body
mass is 77.6058178357468 kg; the right-hand inertia embeds a club contribution.
The file's historical claims of universal authority apply only to reproducing
that model. Moving the file must not silently change past parity results.

The #16539 assembly gate exercises a different source:
`src/engines/physics_engines/pinocchio/models/spec/golfer_canonical.yaml`,
the generated MuJoCo MJCF, and the generated Drake/Pinocchio URDFs. It pins
77.6 kg bare human plus one 0.35 kg club. The URDF exporters additionally
introduce 19 frame links of 0.001 kg each. Neither these totals nor positive
definite inertias establish agreement with published segment anthropometry.
Both canonical hands currently weigh 0.5 kg; Table 4 gives 0.47336 kg male
or 0.43456 kg female at 77.6 kg body mass.

## Decision

Use `src/shared/python/body_segment_parameters/data/de_leva_1996_table4.json`
as the sole published parameter source, through the existing whole-row API
`body_segment_parameters.de_leva_1996.table4_row`. Do not type a second ratio
table or mix endpoint alternatives. Keep its existing transcription digest
and verification tests; a migration is not permission to revise the paper.

Move the unchanged historical YAML into
`shared/models/legacy_simscape_parity/`. The historical Drake loader's
`SHARED_INERTIA_YAML` points explicitly there; its public API and numerical
blueprint remain compatible. No old-path YAML alias remains to masquerade as
the default scientific source. External file-path consumers must select the
quarantined path explicitly. The existing Python API remains the compatibility
surface. Generated models are unchanged in this plan slice.

Quarantine the #16539 numerical expectations in
`legacy_simscape_parity/assembled_model_baseline.json`, identified as
`pre-de-leva-16539` with `migration_pending` status. Retain strict assembly,
basis/scapula and clubhead hold gates. Add bilateral hand discrepancy tests
against both published sexes. These checks report a known gap; they do not
certify the current assembly as de Leva compliant.

## Migration Sequence and Acceptance Gates

1. **Quarantine (This Change).** Preserve historical numbers and their hash;
   update internal file consumers and references. Separate legacy assembly
   regression evidence from the published Table 4 reference tests.
2. **Anatomical Mapping.** Before numerical changes, record explicit sex,
   measured stature/body mass, endpoint row IDs, lengths, local axis maps and
   ownership of every physical segment. Map pelvis/lumbar/thoracic/shoulder
   bodies to non-overlapping trunk partitions; struts must not add duplicate
   trunk mass. Record head/foot observability limits. Reuse the anthropometrics
   records/estimator and model-converter interfaces after verifying their
   current row choices against the whole-row provider.
3. **Physical Parameters.** For each complete row use `m = M * mass_fraction`,
   `c = origin + com_fraction * L * unit_direction` and principal moments
   `I_i = m * (r_i * L)^2` in SI (kg, m, kg m²). Use subject-measured endpoint
   length `L`, or explicitly label stature-scaled reference length as estimated.
   Record the sagittal/transverse/longitudinal-to-body rotation `R`, enforce
   `R R^T = identity`, `det(R) = +1`, and rotate `I_body = R I_principal R^T`.
   Distinguish inertia at COM from joint-origin inertia; translate with
   `m * ((d dot d) identity - d d^T)` only when the destination requires it.
   Enforce positive mass, finite COM, symmetric positive definite tensors and
   principal-moment triangle inequalities. Never smear club mass into a hand.
4. **Atomic Export and Re-Baseline.** Regenerate the canonical spec and all
   engine artifacts together after reviewed mapping evidence. Test actual
   emitted masses, COMs and full tensors against independently computed row
   expectations for both sexes and multiple body sizes. Pin 77.6 kg bare body,
   symmetric bare hands and exactly one separately represented club for the
   reference case; account for numerical frame links separately. Reconcile
   printed rounding explicitly, preserving existing tolerances. Replace the
   historical discrepancy checks only when the physical checks pass; retain
   the frozen legacy fixture for reproducibility. Keep 9b/9c unchanged.
5. **Native Acceptance.** Validate native loaders, frames, joint mapping,
   mass/inertia and rendering for each engine, with Simscape execution and
   model-save acceptance in MATLAB R2025b. Record exact input/output hashes,
   source revision and commands. Dynamics acceptance requires independent
   open-loop replay, not an animation, IK fit, feedback tracking or process exit.

Steps 2–5 remain open under #16527; this ADR closes only the plan/quarantine
scope of #16612. No runtime default is declared scientifically migrated.

## Alternatives Considered

- Overwrite the old YAML immediately: rejected because topology and local
  axes are not a one-to-one de Leva row mapping, and parity would change silently.
- Keep both tables as scientific defaults: rejected because it preserves
  ambiguous authority and the hand/club double-counting risk.
- Broaden tolerances until old numbers pass: rejected; historical regression
  and physical acceptance are distinct evidence sets.

## Consequences and Reproduction

Historical callers keep numerical compatibility through the Python loader,
but direct old-path consumers must migrate. The quarantine does not correct
the historical constants or the current canonical assembly. No optimizer or
native physical acceptance experiment was run for this documentation slice.

Run from the repository root:

```powershell
python3 -m pytest tests/shared_models tests/unit/body_segment_parameters tests/unit/engines/test_assembled_model_ci_16539.py --no-cov
python3 -m pytest tests/integration/test_wave2_cross_repo.py -k TestSharedAnthropometricConfig --no-cov
python3 -m scripts.check_design_manual_governance
python3 scripts/architecture_map_contract.py
```

The calculation-level research reference remains the editable standalone
`docs/research/human_realistic_golfer/human_realistic_golfer.tex`; future
numerical implementation must update it with mapping, parameters, method,
provenance, failed experiments and native evidence. The governed design
manual remains QMD-only; this ADR does not grant publication approval.
