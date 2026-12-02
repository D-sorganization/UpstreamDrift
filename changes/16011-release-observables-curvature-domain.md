---
issue: 16011
summary: "ReleaseObservables now refuses a negative kappa_h_inv_m before any cap relation is checked, closing the negative_kappa_counts_as_capped advisory that the independent exact-head acceptance review of #16028 recorded on the merged WP-1 head: radius_is_capped is a floor test, so a fabricated negative curvature satisfied the ceiling bound, the flag-equals-radii-at-ceiling bound and the re-derived predicate all at once and left the measured set empty, letting the released bundle publish the numeric ceiling as a near-zero curvature measurement; the guard is strict negativity because a stationary or straight hub has kappa zero by construction and must still ship capped, and radius_is_capped states its non-negative domain in its own docstring."
dl_state: "in_review"
next_step: "independent exact-head review of the curvature-domain guard"
branch: "qwen/16011-release-kappa-domain"
---
