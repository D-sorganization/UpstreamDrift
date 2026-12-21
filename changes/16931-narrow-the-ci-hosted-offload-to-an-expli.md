---
issue: 16931
summary: "Narrow the CI hosted offload to an explicit CI_RUNNER_MODE==hosted opt-in on the fixed ubuntu-24.04 image for five read-only gate jobs; CI_RUNNER_MODE is already set to hosted so merging takes effect immediately and must wait for the owner authorization record tracked in #17004; publication, incident-reporting, credentialed and owner-pinned jobs stay on the local fleet lane; follow-up to retired #16931"
branch: "ci/offload-remaining-self-hosted-runs-on"
---
