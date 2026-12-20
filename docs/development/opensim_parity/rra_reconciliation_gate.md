# Track B RRA Mass and Residual Reconciliation Gate — Calculation Reference

Issue: #15793 (A5). Code:
`src/shared/python/opensim_parity/rra_reconciliation_gate.py`, with shared
helpers in `src/shared/python/opensim_parity/gate_common.py`.

## Scope

The gate checks a **precomputed** Residual Reduction Algorithm (RRA) result
for the Track B Rajagopal model. It never runs OpenSim. It covers only the
mass-adjustment and pelvis-residual bullet of A5. Scaling, mass and inertia
differences, muscle checks and moment-arm checks are separate A5 work.

This is a residual-reduction check on an inverse-dynamics pipeline. It is not
inverse kinematics, feedback-assisted tracking, or an open-loop forward
dynamics replay, and a pass says nothing about forward-dynamics
qualification.

## Assumptions, Frames and Units

- Right-handed Z-up frame (`coordinate_frame` = `z_up_rh`). SI units: kg, m,
  N, N·m. All arithmetic is float64.
- The pre-RRA and post-RRA segment masses are given in the same segment order
  as `segment_names`, and every segment mass lies in `[1e-4, 1e3]` kg. The
  domain is a precondition: outside it, float64 addition can absorb a total
  mass change (ulp(2\*\*57) = 32 kg), so an 8 kg breach could vanish from
  `total_mass_abs_delta_kg` while the segment-wise delta stayed under 5 %.
  Segment masses are physiological quantities; a value outside the domain is
  a payload error, not a gate failure.
- `com_shift_m` is the per-segment centre-of-mass displacement RRA applied.
  Only its norm is used, so its frame orientation does not affect the gate.
- The pelvis residual force and moment are sampled at the same `N` nodes,
  with `N` at least 2.
- `moment_reference_point` declares the point the pelvis residual moment is
  expressed about: `pelvis_origin` (default) or `pelvis_com`. Norms are
  invariant to frame rotation but not to the reference point: transporting
  the same wrench by `r` changes the moment by `r × F`. The value is carried
  on the receipt and bound into `receipt_sha256`.
- A `pelvis_com` label is a claim the gate makes you prove. That payload must
  also carry `pelvis_com_offset_m` (`r`, the pelvis origin to pelvis COM
  offset, shape `(N, 3)`) and `pelvis_origin_moments_nm` (the same residual
  moment about the pelvis origin), and the gate requires
  `M_com = M_origin − r × F` within 1e-9 relative. Without the pair a
  mislabelled export hides `r × F` inside the moment limit: 200 N at 0.12 m
  is 24 N·m, well past the 15 N·m peak bound. Both fields must be `None` when
  the reference point is `pelvis_origin`.

## Equations

With pre masses `m_i`, post masses `m'_i`, COM shifts `d_i`, residual force
rows `F_k` and moment rows `M_k` (k = 1..N):

| Receipt field                | Definition                  |
| ---------------------------- | --------------------------- |
| `max_segment_mass_rel_delta` | max_i \|m'\_i − m_i\| / m_i |
| `total_mass_abs_delta_kg`    | \|Σ m'\_i − Σ m_i\|         |
| `total_mass_rel_delta`       | \|Σ m'\_i − Σ m_i\| / Σ m_i |
| `max_com_shift_m`            | max_i ‖d_i‖                 |
| `pelvis_force_rms_n`         | sqrt( (1/N) Σ_k ‖F_k‖² )    |
| `pelvis_force_peak_n`        | max_k ‖F_k‖                 |
| `pelvis_moment_rms_nm`       | sqrt( (1/N) Σ_k ‖M_k‖² )    |
| `pelvis_moment_peak_nm`      | max_k ‖M_k‖                 |

The RMS and peak metrics use `gate_common.row_norm_rms` and
`gate_common.row_norm_peak`, which the Moco tracking gate shares.

## Parameters and Provenance

Every bound is a setting on `RraReconciliationSettings`. **None of the
default values below has a cited source.** Issue #15793 does not state them,
and no in-repo reference derives them. They are engineering placeholders
chosen to the same order as the Track B Moco gate's pelvis RMS limits.
`bounds_status` is therefore `provisional`, and every receipt carries that
status.

| Setting                       | Default                 | Unit | Provenance                                   |
| ----------------------------- | ----------------------- | ---- | -------------------------------------------- |
| `track_id`                    | `track_b_rajagopal_80m` | —    | Track B identity, same as the Moco gate      |
| `coordinate_frame`            | `z_up_rh`               | —    | Repository frame convention                  |
| `bounds_status`               | `provisional`           | —    | No cited source for the numeric bounds       |
| `min_nodes`                   | `2`                     | —    | Fewest nodes for which an RMS is defined     |
| `max_segment_mass_rel_delta`  | `0.05`                  | 1    | Provisional, no cited source                 |
| `max_total_mass_rel_delta`    | `0.02`                  | 1    | Provisional, no cited source                 |
| `max_total_mass_abs_delta_kg` | `1.5`                   | kg   | Provisional, no cited source                 |
| `max_com_shift_m`             | `0.025`                 | m    | Provisional, no cited source                 |
| `max_pelvis_force_rms_n`      | `10.0`                  | N    | Provisional; equals the Moco train RMS limit |
| `max_pelvis_force_peak_n`     | `25.0`                  | N    | Provisional, no cited source                 |
| `max_pelvis_moment_rms_nm`    | `5.0`                   | N·m  | Provisional; equals the Moco train RMS limit |
| `max_pelvis_moment_peak_nm`   | `15.0`                  | N·m  | Provisional, no cited source                 |

Settings contract: relative limits must be at most 1. Each RMS limit must not
exceed its peak limit, because an RMS never exceeds the peak it summarises.
Numeric limits must be finite and above 0, and bool is rejected.
`min_nodes` must be an integer of at least 2.

## Acceptance Criteria

- A payload passes when the solver converged and every metric is at or below
  its limit; a measured value equal to its limit passes.
- **A receipt with `bounds_status` = `provisional` is not A5 acceptance
  evidence.** It records the computation only. A cited source for each bound
  is required first, and adding one means adding a new `bounds_status` value
  and updating this table in the same change. The receipt exposes this as
  `receipt.is_a5_acceptance_evidence` (`False` while provisional), and
  `verify_rra_receipt(..., require_calibrated_bounds=True)` fails closed on a
  provisional receipt so a downstream A5 script cannot accept one by
  accident.
- The receipt is bound to `model_sha256`, `track_id`, `coordinate_frame`,
  `converged`, `segment_names`, `swing_id`, `bounds_status` and the full
  settings. Two models or segment sets therefore never share a
  `receipt_sha256`.
- A receipt never passes without convergence, and every metric on it is a
  finite float ≥ 0. Its identity fields hold the same contract as the
  payload's, and `failure_reasons` is a tuple of `str`.
  `verify_rra_receipt(receipt, settings=...)` re-checks a stored receipt: the
  settings digest, the track, frame and bounds status, `n_nodes` against
  `min_nodes`, the receipt digest, and that the recorded verdict follows from
  the recorded metrics under those settings. A receipt reloaded from JSON
  needs its sequence fields restored to tuples first; raw JSON lists are
  rejected at construction.

## Numerical Method

No solver: closed-form reductions on validated float64 copies. Inputs that are
bool, complex, object-typed, NaN or ±inf are rejected before any metric is
computed; booleans hiding in mixed Python sequences are rejected before
NumPy promotion, and integers beyond 2\*\*53 are rejected instead of losing
precision (the integer bound check reads the signed `min`/`max`, because
`abs(int64(-2**63))` overflows to itself). Segment masses outside
`[1e-4, 1e3]` kg are rejected, and the total-mass sums use `math.fsum`, so a
total-mass change cannot be absorbed by `pre_total`. Payload arrays are
stored as read-only float64 copies. Row-norm
RMS and peak are computed with max-abs scaling so finite vectors near
1e160 or 1e-200 do not overflow or underflow spuriously. Receipt
postconditions also enforce `pelvis_force_rms_n <= pelvis_force_peak_n`,
`pelvis_moment_rms_nm <= pelvis_moment_peak_nm`,
`total_mass_rel_delta <= max_segment_mass_rel_delta`, and that
`total_mass_abs_delta_kg` is zero exactly when `total_mass_rel_delta` is. Every
receipt metric is canonicalised to a builtin `float` with −0.0 folded to
+0.0, so memory and `receipt_sha256` always agree. A finite input so extreme
that a metric overflows float64 (residual rows whose norm exceeds the float64
range) raises `RraNumericContractError` naming that input. `settings_sha256`
is SHA-256 over the sorted-key JSON of the settings, and `receipt_sha256` is
SHA-256 over the sorted-key JSON of every other receipt field, with −0.0
normalised to +0.0 (`gate_common.receipt_sha256`).

## Limitations

- The default bounds are unsourced (see above).
- The gate trusts that the payload arrays really come from the model named by
  `model_sha256`. It cannot check that from the arrays alone.
- The wrench-transport proof binds the payload, not the receipt: the receipt
  records `moment_reference_point` and the moment norms, so a stored receipt
  alone cannot re-prove `M_com = M_origin − r × F`. Re-check a stored payload
  with the exported wrench pair, or keep both alongside the receipt.
- Only pelvis residuals are gated. Reserve actuator demand is A6-1 work.

## Reproduction

```bash
python3 -m pytest tests/unit/opensim/test_track_b_rra_reconciliation_gate_15793.py
```

```bash
python3 -O -m pytest tests/unit/opensim/test_track_b_rra_reconciliation_gate_15793.py
```

## Failed Experiments

None recorded. No live RRA run has been gated yet.
