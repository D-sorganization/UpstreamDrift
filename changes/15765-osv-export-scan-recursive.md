---
issue: 15765
summary: "Fix OSV Monitor main-red (run 48728075548): export scan now passes --recursive and ./, matching the scanner action. A non-recursive scan of . only saw the empty root requirements-tools.txt and osv-scanner exited 128 (No package sources found), which the monitor classified as a crash."
dl_state: "in_review"
next_step: "Merge the PR after CI; next scheduled OSV Monitor run should complete (findings reported via artifact, not a crash)."
owner: "muse-ogl-fix-ud-osv"
branch: "muse-ogl-fix-ud-osv"
paths: ".github/workflows/security-osv-monitor.yml,tests/ci/test_security_osv_monitor_workflow.py"
---
