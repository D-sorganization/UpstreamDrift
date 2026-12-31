# Motion Pipeline to REST API

## Responsibilities

`MotionPipeline` owns adapter → preprocessing → scaling → inverse kinematics →
matching. `motion_pipeline.api.create_app` owns HTTP input validation, uploaded
file handling and response translation. `PipelineRequest.to_pipeline_config`
is the request adapter; extend this mapping when adding configuration fields.

## Data Contract

Use `motion_pipeline.contracts` for stage payloads and `MotionMatchingResult`.
Preserve source format, adapter options, ordered preprocessing, scaling,
backend names, model path and cost weights. Do not assume a common coordinate
frame or units across imported formats: inspect the selected source adapter
and canonical contract. Production MuJoCo matching requires a real model;
experimental backend declarations are not proof of supported execution.

Both upload routes return the matched rig in
`result.matched_trajectory.skeleton` when a trajectory is available. Read the
joint layout from that rig. For marker and keypoint captures without a supplied
rig, the [inference rules](../../motion_pipeline/README.md#how-the-pipeline-infers-a-skeleton)
can produce an articulated skeleton or a generic fallback. The detector point
count alone does not determine the number of joint coordinates.

For an augmented OpenCap TRC upload, `source_format=opencap_session` selects
the OpenCap adapter even after temporary file renaming. The pipeline loader
projects its named observations into marker frames in metres. The inferred
LaiUhlrich2022 rig fits augmented sites only. Detector labels remain available
in `unmodelled_markers`. Direct adapter calls still return canonical observations.

A `MarkerTrajectory` may carry segment rotations aligned to its marker frames.
Columns are local axes in the source frame. MVNX uses scalar-first quaternions.
An empty sample map means no orientation was measured at that instant.
Missing sensor mounts, neutral transforms and camera calibration stay absent.
JSON retains these channels. Position-only writers require `allow_lossy=True`
to drop them and identify the losses in the receipt. Neither upload route
requires new parameters.

## Lifecycle and Failures

The request creates pipeline configuration and runs the ordered stages.
`InvalidInputError` identifies caller contract violations; internal stage faults
must remain distinguishable from HTTP client errors. `UnverifiedRW3SchemaError` is preserved through `StageResult(error_kind="unverified_schema")`
and `_raise_stage_failure`, and `_raise_http_for_pipeline_error` maps it to HTTP `422`
on both `/run` and `/run-config` (distinct from generic `ValueError -> 400` and
`RuntimeError -> 500`). `_SOURCE_FORMAT_DESCRIPTION` is shared by `PipelineRequest`
and `run_pipeline` and lists all registered source formats (including `mvnx`,
`qtm_tsv`, and `rw3`). Strict hook failures use
`HookExecutionError`. Inspect the API response mapping when changing stage
failure classification; do not flatten failures into successful empty results.

A completed MuJoCo rollout with finite joint tracking RMSE above the configured
limit reports `metadata.status = "tracking_limit"`. The orchestrator maps that
status to `InvalidInputError` and both upload routes return HTTP 400 with the
measured error, limit and retry guidance in `detail`. A solver runtime exception
or non-finite tracking RMSE remains an internal fault (HTTP 500). The decision
uses the solver status and does not depend on message wording.

## Evidence

- [Request and Response Mapping](../../../src/shared/python/motion_pipeline/api.py)
- [Stage Orchestration](../../../src/shared/python/motion_pipeline/orchestrator.py)
- [API Integration Tests](../../../tests/unit/motion_pipeline/orchestrator/test_api.py)
- [Tracking Limit Upload Tests](../../../tests/unit/motion_pipeline/orchestrator/test_tracking_limit.py)
- [Runnable Pipeline Guide](../../motion_pipeline/README.md)

## Rationale

Keep scientific execution behind the same pipeline contract for Python and
HTTP callers. Update configuration mapping and API tests in the same PR as
public pipeline changes. Context freshness is separate from engine qualification.
