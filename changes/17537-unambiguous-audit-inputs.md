---
issue: 17537
summary: "Reject repeated JSON keys in audit inputs and reject null package versions in waiver manifests."
branch: "codex/17537-audit-inputs"
paths: "scripts/ci/check_pip_audit_waivers.py,tests/unit/test_pip_audit_waivers.py"
---

Valid waivers with omitted versions remain supported. The committed manifest and its retirement date are unchanged.
