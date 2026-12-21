---
issue: 15786
summary: "Privacy-safe C3D metadata schema validator and anthropometry normalizer (Refs #15786 slice; epic remains open for WP-2..WP-6); exact-head review blockers closed: marker identifier allowlist + raw-subject rejection, contract-typed public boundary, cohort/baseline consistency, anthropometry bounds, absolute contained CAPTURE_DATA_DIR; privacy-integrity follow-ups closed: rejected values are reduced to redacted typed detail in every diagnostic (message, args, .value, chains), direct receipt construction is contract-typed on the same rules as the sanitizer path, the trusted capture-profile marker vocabulary is enforced at both the receipt and the canonical export boundary, and the 16-segment partition carries a declared provenance id over storage frozen at validation time; the request resolver's last echo is closed, so caller-chosen keyword names become a stable code plus a count and are never reproduced in the message, repr, args or an operator log line"
branch: "feat/upstreamdrift-15786-slice-3112"
paths: "src/shared/python/motion_matching/c3d_privacy_metadata_schema.py,tests/unit/motion_matching/test_c3d_privacy_metadata_schema_15786.py"
---
