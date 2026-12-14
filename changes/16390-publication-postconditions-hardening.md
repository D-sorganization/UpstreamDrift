---
issue: 16390
summary: "Harden the ADR-0001 publication projection boundary: raise PublicationContractError directly from the camera-identity and mutable-branch-link postconditions and the payload schema check so they stay fail-closed under DBC_LEVEL=off/warn, refuse a missing ReleaseGates declaration with PublicationContractError instead of AttributeError, and document that qualification_evidence is validated but not emitted in the pinned v1 field set."
dl_state: "in_review"
next_step: "Review and merge through the merge queue; IK/inverse-dynamics wiring remains open in epic #16390"
branch: "fix/16390-publication-postconditions"
---
