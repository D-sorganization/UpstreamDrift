# Swing Variation Requests and Phase Alignment

A `SwingVariationSpec` describes a requested flexible-shaft swing. Set
`target_chs_mph` to ask the solver for an impact speed, or set the dimensionless
`tempo_scale` to prescribe the body timing directly. Omitting both keeps the
baseline timing. For example, `arc_length_scale=1.12` requests a 12% increase
in the grip center's backswing arc. Store `spec.content_sha256()` in the
result's `spec_hash`. Only a solved trajectory can supply an achieved speed.

## Event Alignment

Use strictly increasing elapsed seconds from address through the last sample.
Supply the top and impact indices from the same record. The
[v1 fixture](../../tests/unit/swing_comparison/fixtures/variation_v1.json)
sets the phase anchors at address (0), top (0.5), impact (0.8) and finish (1).
If the record ends at impact, impact takes phase 1. Compare records with
different endpoints by event index before comparing phases.

Between anchors `(t0, p0)` and `(t1, p1)`, the phase at time `t` is
`p0 + (t - t0) / (t1 - t0) * (p1 - p0)`. This preserves nonuniform sample
spacing and makes the result invariant to uniform tempo scaling. Index-based
interpolation would misplace irregular samples. The calculation rejects
distinct times that round to the same phase. Use physical time for derivatives
and shaft integration because the phase slope can change at an event.

```python
from src.shared.python.swing_comparison.variation import SwingVariationSpec, normalized_phase

spec = SwingVariationSpec(target_chs_mph=125)
phase = normalized_phase((0.0, 0.35, 0.7, 1.0, 1.2), top_index=2, impact_index=3)
assert phase == (0.0, 0.25, 0.5, 0.8, 1.0)
```

Run `python -m pytest tests/unit/swing_comparison/test_variation.py` to check
event placement, timing invariance and request validation. These checks use
synthetic samples and make no claim about the feasibility of a requested speed.
