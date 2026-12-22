---
issue: 17056
summary: "Add the 14-day pip-audit waiver for CVE-2026-137940 (transitive pillow 13.0.0, no fixed release)"
dl_state: "in_review"
next_step: "Re-evaluate pillow against the upstream advisory by 2026-12-28, and remove the waiver on either a fixed release or the 2027-01-04 expiry, whichever comes first."
branch: "chore/17056-pip-audit-waiver-cve-2026-137940"
paths: "scripts/config/pip_audit_waivers.json,tests/unit/test_pip_audit_waiver_cve_2026_137940.py"
---
