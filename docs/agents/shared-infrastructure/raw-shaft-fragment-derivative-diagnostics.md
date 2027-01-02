### Raw Shaft Fragment Derivative Diagnostics

Reuse the curated `motion_matching.historical_fit.FragmentDerivativeOptions`,
`FragmentDerivativeCheck`, `FragmentDerivativeAssessment`,
`assess_fragment_derivatives` and `optional_fragment_derivatives`. The pure core
uses canonical `CameraProjection` and public `MarkerLinearizer` data; no native
state, FK, solver or renderer is duplicated. Results are immutable raw px/rad
checks with strict order/units and explicit unavailable/bound-limited nulls.
Source/model/clock authentication remains in canonical workspace admission.
See [Procedure](../../development/necromatcher-shaft-fragment-diagnostics.md).
