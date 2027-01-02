## Swing Report Capture Manifest

Use `src.shared.python.reporting.swing_report.validate_manifest(document)` to
read [capture manifest v1](../../../schemas/swing-report-manifest-v1.json).
Add `clock.impact_offset_ms` to each elapsed time for impact-relative plots.
All metrics reference one event table. Wrist sign pairs are ordered by flexion
then ulnar deviation. A missing channel carries units, a reason and an explanation.
Call `to_dict()` for an independent JSON copy. Cross-engine publication still
requires the separate `validate_swing_report` contract and its withholding rules.
