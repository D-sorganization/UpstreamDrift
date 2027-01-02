## Historical Research Fit Jobs

The optional `motion_matching.pipeline.MarkerLinearizationPlant` capability
creates a `MarkerLinearizer` returning immutable `MarkerLinearization` world
points and native-coordinate derivatives. It does not extend the required
`MatchingPlant` protocol. Historical fitting combines this owner-provided
derivative with `CameraProjection.project_jacobian`; unsupported providers
retain finite differences and malformed advertised providers fail closed.
See [Analytic Marker Derivatives](../../development/necromatcher-analytic-marker-derivatives.md).

The workspace facade exports `NativeRefitOptions` and `start_native_refit` for
immutable source-bound historical refits. Reuse `motion_matching.jobs` for owned
job execution, cancellation, manifests and recovery. `MatchingWorkOutcome`
retains explicit rejection after computational success and serializes publication
against cancellation. The native worker uses canonical image evidence and Hermite
MAP fitting with immutable warm-start samples; source PTS and unqualified camera
assumptions cannot certify physical derivatives or joint efforts. See the
[Necromatcher Native Fitting Procedure](../../development/necromatcher-native-fit.md).

The canonical estimation facade exports `initialize_authored_hermite` and its immutable receipt DTOs. Historical fitting exports `initialize_image_trajectory` for explicit seed authoring without optimization; `fit_image_trajectory` shares preparation/result assembly while preserving original priors and pixels. Reuse `NativeFitBinding.authored_coordinate_bounds()` for captured definition/XML/unit-bound authored radian ranges; compiled joint limits remain disabled. See [Authored Initialization](../../development/necromatcher-authored-initialization.md) and [Authored Ranges](../../development/necromatcher-authored-ranges.md).

`historical_fit.ImageSplineStart` and the optional exact start on `fit_image_trajectory` preserve physical Hermite coefficients, native model/order identities and the original knot clock. Reuse `workspace.necromatcher_spline.preserved_fit_spline` for SDK-free plan/worker recall, and `refit_plan.baseline_config` for complete canonical recipes across both hosts. See [Saved-Spline Restart](../../development/necromatcher-saved-spline-restart.md).
