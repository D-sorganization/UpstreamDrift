---
issue: 16994
summary: "Release companion publication jobs run their pinned install and every companion build/verify/acquisition call through one job-local virtualenv pinned once under the runner's job-temp directory (never the checkout, so the publication clean-tree gate keeps passing), and the Debian PEP 668 externally managed interpreter can no longer fail the main-branch release workflow."
branch: "fix/ud16994-release-venv"
---
