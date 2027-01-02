---
issue: 17145
summary: "test(physics): pin spatial gate verifier recomputation paths (ready verdict, extent/inertia forgery, no placeholder digest)"
dl_state: "in_review"
next_step: "Merge after #16900 lands; module skips on cold main (runtime absent) and executed 17 passed against staged #16900 runtime, normal and -O; neuter ready comparison kills 3 tests; neutered extent/inertia component checks each kill their forged-record test (sealed with honest ready=True)"
branch: "feat/upstreamdrift-17145-slice-12231312"
---
