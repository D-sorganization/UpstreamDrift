---
issue: 16739
summary: "Adopts the Two-Schema Angular-Speed and Energy-Transfer Reporting Standard"
---

`src/shared/python/biomechanics/two_schema_reporting.py` (panel `th_2bfb9bb4448c`,
parent #16735) is the canonical Schema A (`angular_speed_schema`) and Schema B
(`energy_transfer_schema`) ingress, so a peak angular speed or a segment-to-segment
transfer means the same thing in an engine receipt and in prose. Body-fixed and
inertial rates can no longer be conflated: `frame` is a closed enum
(`z_up_rh` | `segment_local_rh`), free-text labels are rejected, and an `axis` pairs
only with `quantity: signed_component`. Every number is a finite canonical binary64
with `-0.0` normalised, so `canonical_sha256` digests agree across engines.
Schema B closes the target work-energy balance per record
(`abs(dE_tgt - (W_if + W_ext_tgt)) <= closure_tolerance_j`) and the source side
across a chain in `validate_energy_ledger`, because a source segment also receives
upstream interface work (#16737 Run-3 thorax); `assess_energy_transfer_claim` fails
closed on kinematic peak ordering, which proves sequencing, not transfer.
`verify_body_world_angular_frame_parity` and `absolute_norm_bounds` gate the SO(3)
and triangle-inequality claims. Offline zero-mock coverage:
`tests/unit/biomechanics/test_two_schema_parity_16739.py`.
