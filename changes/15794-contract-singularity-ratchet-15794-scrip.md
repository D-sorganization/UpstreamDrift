---
issue: 15794
summary: "Contract-singularity ratchet (#15794): scripts/ci/check_contract_singularity.py fails on any new definer of SimulationOutput or DynamicsQuery or a new *_reference_fixture.py module, and on stale baseline entries; baseline grandfathers today's 3 SimulationOutput classes and 2 A1 fixture modules"
dl_state: "in_review"
next_step: "Merge the PR after exact-head acceptance review; later slices consolidate the grandfathered duplicates and shrink the baseline."
branch: "deepseek/15794-contract-singularity-gate"
---
