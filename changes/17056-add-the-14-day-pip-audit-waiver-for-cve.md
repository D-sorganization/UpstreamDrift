---
issue: 17056
summary: "Add the 14-day pip-audit waiver for CVE-2026-137940 (transitive pillow 13.0.0, no fixed release)"
dl_state: "in_review"
next_step: "Merge the waiver, then re-evaluate pillow once upstream ships a fixed 13.x release before the 2027-01-04 expiry."
branch: "chore/17056-pip-audit-waiver-cve-2026-137940"
paths: "scripts/config/pip_audit_waivers.json,tests/unit/test_pip_audit_waiver_cve_2026_137940.py"
---
