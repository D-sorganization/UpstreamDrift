---
issue: 15445
summary: "Add shared grip-hand frame contract, immutable rest-pose buffers, mesh integrity validator, and single-application shaft-roll conformance suite; drop the inert mesh handedness argument, pin the collected backend floor, restore the 1e-6 cross-hand roll invariant, and bind the declared frame handedness to the posed mesh at the procedural_skin shipping seam; build the conformance matrix lazily per case so no single test exceeds the repo's 60 s pytest-timeout budget; pin the five contract precondition guards that mutation replay showed no test could fail"
---
