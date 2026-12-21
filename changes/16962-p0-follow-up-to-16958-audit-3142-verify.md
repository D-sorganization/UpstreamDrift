---
issue: 16962
summary: "P0 follow-up to #16958 (audit 3142): verify_chain_receipt now pins schema/coordinate_frame/units, a canonical R11 shaft-spec digest, an RFC-8259 receipt_sha256 seal, the impact-window horizon and a physical SI deflection envelope; refuses bool/NaN/inf/Fraction/-0.0/surrogate records and recorded-fail contradictions; verifier split into club_shaft_receipt (file-size budget), the committed receipt re-sealed, and reports/matched_swing_ledger.json regenerated for the new receipt bytes. Closes #16962."
---
