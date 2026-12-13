# Legacy Simscape Parity Quarantine

These files preserve historical regression expectations, not published human
anthropometry. See [ADR-0064](../../../docs/adr/0064-de-leva-inertia-migration.md)
for the migration sequence, mapping requirements and acceptance gates.

- `golf_humanoid_inertia.yaml` is the unchanged historical Simscape fixture.
  Its original provenance comments are retained as historical evidence.
- `assembled_model_baseline.json` pins the separate pre-de-Leva canonical
  assembly tested by #16539, including exporter frame-link mass. It is not
  derived from the Simscape fixture and is not a de Leva acceptance record.

New scientific consumers must use the whole-row Table 4 provider at
`src/shared/python/body_segment_parameters/de_leva_1996.py`. No cylinder
constants, rounded canonical hand masses or club contributions may be
represented as published bare-hand anthropometry.
