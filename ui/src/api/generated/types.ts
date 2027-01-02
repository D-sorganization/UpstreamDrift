/**
 * AUTO-GENERATED FILE - DO NOT EDIT BY HAND.
 *
 * TypeScript mirror of the API contract defined by the Pydantic models in
 * src/api/models/ and the FastAPI route response models (src/api/server.py).
 *
 * Regenerate with:
 *     python scripts/generate_ui_api_types.py
 *
 * Freshness is enforced by tests/api/test_generated_ui_api_types.py.
 * See issue #7447.
 */

/**
 * A single AIP server capability. See issue #763
 */
export interface AIPCapability {
  /** Capability name */
  name: string;
  /** Capability version */
  version: string;
  /** Supported methods */
  methods: string[];
}

/**
 * Response model for AIP capability negotiation. See issue #763
 */
export interface AIPHandshakeResponse {
  /** Server identifier */
  server_name: string;
  /** JSON-RPC version */
  protocol_version: string;
  /** Available capabilities */
  capabilities: AIPCapability[];
  /** All supported RPC method names */
  supported_methods: string[];
}

/**
 * API key creation model.
 */
export interface APIKeyCreate {
  /** Friendly name for the API key */
  name: string;
}

/**
 * API key response model.
 */
export interface APIKeyResponse {
  id: number;
  name: string;
  key?: string | null;
  is_active: boolean;
  last_used?: string | null;
  usage_count: number;
  created_at: string;
  expires_at?: string | null;
}

/**
 * Response for the active theme.
 */
export interface ActiveThemeResponse {
  name: string;
  is_builtin: boolean;
  colors: Record<string, string>;
}

/**
 * Request model for sending commands to multiple actuators at once. See issue #1198
 */
export interface ActuatorBatchCommandRequest {
  /** List of actuator commands */
  commands: ActuatorCommandRequest[];
}

/**
 * Request model for sending commands to individual actuators. Preconditions: - actuator_index must be non-negative - control_type must be a known type See issue #1198
 */
export interface ActuatorCommandRequest {
  /** Index of the actuator to command */
  actuator_index: number;
  /** Command value (meaning depends on control_type) */
  value: number;
  /** Control type: constant, polynomial, pd_gains, trajectory */
  control_type: string;
  /** Additional parameters (e.g., polynomial coefficients, PD gains) */
  parameters?: Record<string, unknown> | null;
}

/**
 * Response model for actuator command acknowledgment. See issue #1198
 */
export interface ActuatorCommandResponse {
  /** Actuator that was commanded */
  actuator_index: number;
  /** Value actually applied */
  applied_value: number;
  /** Control type used */
  control_type: string;
  /** Status message */
  status: string;
  /** Whether value was clamped to limits */
  clamped: boolean;
}

/**
 * Descriptor for a single actuator. See issue #1198
 */
export interface ActuatorInfo {
  /** Actuator index */
  index: number;
  /** Actuator/joint name */
  name: string;
  /** Active control type */
  control_type: string;
  /** Current command value */
  value: number;
  /** Minimum allowed value */
  min_value: number;
  /** Maximum allowed value */
  max_value: number;
  /** Physical units */
  units: string;
  /** Associated joint type */
  joint_type: string;
}

/**
 * Response model for the actuator control panel state. See issue #1198
 */
export interface ActuatorPanelResponse {
  /** Total actuator count */
  n_actuators: number;
  /** Per-actuator descriptors */
  actuators: ActuatorInfo[];
  /** Supported control types */
  available_control_types?: string[];
  /** Active engine name */
  engine_name: string;
}

/**
 * Response model for actuator/control state. See issue #1209
 */
export interface ActuatorStateResponse {
  /** Active control strategy */
  strategy: string;
  /** Number of actuated joints */
  n_joints: number;
  /** Names of all joints */
  joint_names: string[];
  /** Current applied torques */
  torques: number[];
  /** Target positions if set */
  target_positions?: number[] | null;
  /** Target velocities if set */
  target_velocities?: number[] | null;
  /** Proportional gains */
  kp: number[];
  /** Derivative gains */
  kd: number[];
  /** Integral gains */
  ki: number[];
  /** Per-joint details */
  joints: JointInfoResponse[];
  /** All available control strategies */
  available_strategies: Record<string, string>[];
}

/**
 * Request model for per-actuator parameter updates. Preconditions: - strategy must be a known control strategy - torques, if provided, must be a list of floats - gains must be positive when provided See issue #1209
 */
export interface ActuatorUpdateRequest {
  /** Control strategy (pd, pid, zero, etc.) */
  strategy?: string | null;
  /** Per-joint torque values */
  torques?: number[] | null;
  /** Proportional gain(s) */
  kp?: number | number[] | null;
  /** Derivative gain(s) */
  kd?: number | number[] | null;
  /** Integral gain(s) */
  ki?: number | number[] | null;
  /** Target joint positions (rad) */
  target_positions?: number[] | null;
  /** Target joint velocities (rad/s) */
  target_velocities?: number[] | null;
}

export interface AimContextSchema {
  source_to_target_rotation?: number[][];
  revision: number;
}

/**
 * The pace and line that hole a /simulate-3d putt (the desktop read).
 */
export interface AimSolve3DResponse {
  putter_speed_mps: number;
  aim_heading_deg: number;
  break_m: number;
  holed: boolean;
  converged: boolean;
}

/**
 * Caller-supplied lineage and identity assertions.
 */
export interface AnalysisContextV2 {
  authority?: DatasetAuthorityV2 | null;
  player_identity?: PlayerIdentityV2;
  session_identity?: SessionIdentityV2;
  order_evidence?: OrderEvidenceV2;
  transformations: TransformRecordV2[];
  sources: SourceFileReferenceV2[];
  source_units?: Record<string, string>;
}

export interface AnalysisLineageV2 {
  dataset_fingerprint_sha256: string;
  authority?: DatasetAuthorityV2 | null;
  transformations: TransformRecordV2[];
  sources: SourceFileReferenceV2[];
  backing_records: BackingRecordV2[];
}

/**
 * Response model for aggregated analysis metrics. Provides statistical summary of simulation metrics over time. See issue #1203
 */
export interface AnalysisMetricsSummary {
  /** Name of the metric */
  metric_name: string;
  /** Current value */
  current: number;
  /** Minimum observed value */
  minimum: number;
  /** Maximum observed value */
  maximum: number;
  /** Mean value over time window */
  mean: number;
  /** Standard deviation */
  std_dev: number;
}

/**
 * Request model for biomechanical analysis. Preconditions: - analysis_type must be a known analysis type - export_format must be a supported format
 */
export interface AnalysisRequest {
  /** Type of analysis (kinematics, kinetics, etc.) */
  analysis_type: string;
  /** Source of data (simulation, c3d, video) */
  data_source: string;
  /** Analysis parameters */
  parameters?: Record<string, unknown>;
  /** Optional analysis input data such as trajectories or timebases */
  data?: Record<string, unknown>;
  /** Output format */
  export_format: string;
}

/**
 * Response model for biomechanical analysis. Postconditions: - analysis_type must match the original request - results must be non-empty on success
 */
export interface AnalysisResponse {
  /** Type of analysis performed */
  analysis_type: string;
  /** Whether analysis completed successfully */
  success: boolean;
  /** Analysis results */
  results: Record<string, unknown>;
  /** Generated visualization files */
  visualizations?: string[] | null;
  /** Path to exported results */
  export_path?: string | null;
}

/**
 * Response model for analysis statistics endpoint. See issue #1203
 */
export interface AnalysisStatisticsResponse {
  /** Current simulation time */
  sim_time: number;
  /** Number of samples collected */
  sample_count: number;
  /** Statistical summaries per metric */
  metrics: AnalysisMetricsSummary[];
  /** Time series data for plotting (metric_name -> values) */
  time_series?: Record<string, number[]> | null;
}

/**
 * Bounded inline data and an analysis request; paths are never accepted.
 */
export interface AnalyzePayload {
  records: Record<string, unknown>[];
  analysis: FlexibleAnalysisPayload;
}

/**
 * V2 request with explicit dataset, transformation, and identity context.
 */
export interface AnalyzePayloadV2 {
  records: Record<string, unknown>[];
  analysis: FlexibleAnalysisPayload;
  context?: AnalysisContextV2;
  model_provenance: ModelProvenanceV2[];
}

/**
 * Calibrated arm frames, swing-event frames and export provenance.
 */
export interface AnatomicalEventTableRequest {
  time_s: number[];
  events: Record<string, number>;
  handedness: string;
  event_source: string;
  receipt_path: string;
  arms: Record<string, ArmFrames>;
  format: "json" | "csv";
}

/**
 * Appearance preferences for the web shell.
 */
export interface AppearanceSettings {
  /** Preferred theme name (must match a theme from GET /themes). */
  theme_id: string;
  /** Root font scale multiplier (0.5–2.0). */
  font_scale: number;
}

/**
 * Segment frames of one side; ``radius`` defaults to ``forearm``.
 */
export interface ArmFrames {
  humerus: SegmentFrames;
  forearm: SegmentFrames;
  hand: SegmentFrames;
  radius?: SegmentFrames | null;
}

export interface ArmShotRequest {
  prepared_shot_id: string;
  context_revision: number;
}

export interface ArmShotResponse {
  prepared_shot_id: string;
  arm_token: string;
  state: string;
}

/**
 * The browsable part library.
 */
export interface AssemblyCatalogResponse {
  categories: AssemblyCategory[];
  parts: AssemblyPart[];
}

/**
 * A catalog category id and its display label.
 */
export interface AssemblyCategory {
  id: string;
  label: string;
}

/**
 * Whether the candidate drop is allowed, and why.
 */
export interface AssemblyDropDecision {
  accepted: boolean;
  reason: string;
  part_id: string;
  host_port: string;
  findings: AssemblyFinding[];
}

/**
 * An assembly to rebuild and serialize.
 */
export interface AssemblyExportRequest {
  /** Base part id */
  base_part_id: string;
  /** Drops applied in order */
  steps?: AssemblyStep[];
  /** Export format */
  format: "urdf" | "mjcf";
  /** Export despite validation errors */
  force: boolean;
}

/**
 * Serialized assembly content.
 */
export interface AssemblyExportResponse {
  format: "urdf" | "mjcf";
  content: string;
  validation: AssemblyValidation;
}

/**
 * One composition-validation finding.
 */
export interface AssemblyFinding {
  code: string;
  severity: string;
  message: string;
  elements?: string[];
  category: string;
}

/**
 * A catalog part that can be dragged into an assembly.
 */
export interface AssemblyPart {
  part_id: string;
  name: string;
  category: string;
  description: string;
  ports: AssemblyPort[];
}

/**
 * A part instance inside the assembly (base first).
 */
export interface AssemblyPlacedPart {
  instance_id: string;
  part_id: string;
  host_port: string | null;
  host_instance: string | null;
  links: string[];
  joints: string[];
}

/**
 * An assembly to rebuild, plus an optional drop to evaluate (drag hover).
 */
export interface AssemblyPlanRequest {
  /** Base part id */
  base_part_id: string;
  /** Drops applied in order */
  steps?: AssemblyStep[];
  /** Drop to evaluate without applying it */
  candidate?: AssemblyStep | null;
}

/**
 * A typed attachment port (``AttachmentPoint.to_dict`` shape).
 */
export interface AssemblyPort {
  name: string;
  link_name: string;
  role: string;
  interface_frame?: Record<string, number[]>;
  tags?: string[];
  max_payload_kg?: number | null;
  port_type?: string | null;
  polarity?: string | null;
}

/**
 * The rebuilt assembly: tree, placed parts, free sockets, validation.
 */
export interface AssemblyStateResponse {
  model: ModelExplorerResponse;
  placed: AssemblyPlacedPart[];
  free_sockets: AssemblyPort[];
  validation: AssemblyValidation;
  drop?: AssemblyDropDecision | null;
}

/**
 * One drop: put ``part_id`` on the host socket ``host_port``.
 */
export interface AssemblyStep {
  /** Catalog part id */
  part_id: string;
  /** Model-level name of the host socket */
  host_port: string;
}

/**
 * Composition validation for the assembled model.
 */
export interface AssemblyValidation {
  ok: boolean;
  findings: AssemblyFinding[];
}

export interface AssetRequest {
  id: string;
  source_path: string;
}

/**
 * One descriptive association or a typed unavailable state.
 */
export interface AssociationEstimateV1 {
  state: "available" | "unavailable";
  reason_code?: "insufficient_samples" | "insufficient_groups" | "constant_x" | "constant_y" | "constant_both" | null;
  sample_count: number;
  group_count: number;
  pearson_r?: number | null;
  spearman_r?: number | null;
  slope?: number | null;
  intercept?: number | null;
  r_squared?: number | null;
  ci_lower?: number | null;
  ci_upper?: number | null;
  interval_withheld_reason?: "insufficient_degrees_of_freedom" | "clustered_observations" | null;
}

export interface AvailabilityV1 {
  state: "available" | "unavailable";
  reason_code?: string | null;
  message?: string | null;
  observed_count: number;
  required_count: number;
}

export interface AvailabilityV2 {
  result_path: string;
  state: "available" | "unavailable";
  reason_code?: string | null;
  message?: string | null;
  observed_count?: number | null;
  required_count?: number | null;
}

/**
 * Stable reference to exactly one input record without copying values.
 */
export interface BackingRecordV2 {
  record_sha256: string;
  shot_id?: string | null;
  session_id?: string | null;
  source_row?: number | string | null;
  source_id?: string | null;
  unlinked_reason?: "no_source_reference_declared" | "session_not_linked_to_source_reference" | null;
}

/**
 * One named putter head from the shared core (#14461).
 */
export interface BalancePresetResponse {
  key: string;
  name: string;
  head_mass_kg: number;
  moi_kg_m2: number;
  hosel_toe_m: number;
  hosel_forward_m: number;
}

/**
 * Every core balance preset, for the balance-type selectors.
 */
export interface BalancePresetsResponse {
  presets: BalancePresetResponse[];
}

/**
 * Trajectory and summary metrics for a single flight model.
 */
export interface BallFlightModelResult {
  model_name: string;
  model_key: FlightModelType;
  coefficients: Record<string, number>;
  trajectory: BallFlightTrajectorySample[];
  summary: BallFlightSummary;
}

/**
 * Request to simulate a single ball-flight trajectory.
 */
export interface BallFlightSimulationRequest {
  /** Initial ball speed [m/s] */
  ball_speed_mps: number;
  /** Vertical launch angle [deg] */
  launch_angle_deg: number;
  /** Horizontal launch azimuth [deg] */
  azimuth_angle_deg: number;
  /** Initial spin rate [rpm] */
  spin_rate_rpm: number;
  /** Spin-axis tilt [deg] */
  spin_axis_tilt_deg: number;
  /** Wind speed [m/s] */
  wind_speed_mps: number;
  /** Wind direction [deg] */
  wind_direction_deg: number;
  /** Ball-flight model identifier */
  model_name: FlightModelType;
  /** Optional list of flight models for overlay comparison. When provided, the response carries one result per (deduplicated) model; the top-level trajectory/summary mirror the first entry for backwards compatibility. */
  models?: FlightModelType[] | null;
  /** Maximum simulation time [s] */
  max_time_s: number;
  /** Returned trajectory sample interval [s] */
  time_step_s: number;
}

/**
 * Response containing ball-flight trajectories and summary metrics. The top-level ``model_name``/``trajectory``/``summary`` fields describe the first requested model (backwards compatible with single-model clients); ``results`` carries one entry per requested model for overlay comparison (issue #7456). ``spin_readout`` and ``impact_contract`` come from the shared headless spin-view core (#18320, #18328).
 */
export interface BallFlightSimulationResponse {
  model_name: string;
  model_key: FlightModelType;
  coefficients: Record<string, number>;
  trajectory: BallFlightTrajectorySample[];
  summary: BallFlightSummary;
  results: BallFlightModelResult[];
  spin_readout: BallFlightSpinReadout;
  impact_contract: Record<string, unknown>;
}

/**
 * Versioned spin readout shared by API, MCP, CLI, PyQt and web (#18320).
 */
export interface BallFlightSpinReadout {
  schema_version: string;
  spin_rate_rpm: number;
  axis_tilt_deg: number;
  spin_axis_unit: number[];
  display_rev_per_sec: number;
  display_period_s: number | null;
  slowdown_factor: number;
  curve_direction: string;
  curve_label: string;
}

/**
 * Request for the headless spin-axis view (issue #18320).
 */
export interface BallFlightSpinViewRequest {
  /** Initial spin rate [rpm] */
  spin_rate_rpm: number;
  /** Spin-axis tilt [deg] */
  spin_axis_tilt_deg: number;
  /** Lateral deviation of the drawn flight [m]; + is left */
  drawn_lateral_deviation_m?: number | null;
  /** Ball rotation phase on its spin axis [rad] */
  spin_angle_rad: number;
  /** Illustrative impact cycle position; wraps to [0, 1) */
  cycle_pos: number;
  /** On-screen spin slowdown factor */
  slowdown_factor: number;
}

/**
 * Versioned spin-axis view from the shared headless core (#18320).
 */
export interface BallFlightSpinViewResponse {
  schema_version: string;
  spin_readout: BallFlightSpinReadout;
  spin_axis_unit: number[];
  ball_frame: Record<string, unknown>;
  impact_frame: Record<string, unknown>;
  impact_contract: Record<string, unknown>;
}

/**
 * Scalar trajectory metrics.
 */
export interface BallFlightSummary {
  carry_m?: number | null;
  apex_m: number;
  flight_time_s: number;
  landing_angle_deg?: number | null;
  lateral_deviation_m?: number | null;
  termination: string;
  terminal_event: boolean;
  actual_horizon_s: number;
  landed: boolean;
}

/**
 * Single sampled trajectory point.
 */
export interface BallFlightTrajectorySample {
  time_s: number;
  position_m: number[];
  velocity_mps: number[];
}

export interface BaselineProvenanceV1 {
  baseline_id: string;
  version: string;
  source_url: string;
  license: string;
  table_sha256: string;
  contract_version: string;
}

/**
 * Response model for biomechanics metrics. See issue #1209
 */
export interface BiomechanicsMetricsResponse {
  /** Current simulation time */
  sim_time: number;
  /** Club head speed (m/s) */
  club_head_speed?: number | null;
  /** Total kinetic energy (J) */
  kinetic_energy?: number | null;
  /** Total potential energy (J) */
  potential_energy?: number | null;
  /** Current joint positions */
  joint_positions: number[];
  /** Current joint velocities */
  joint_velocities: number[];
  /** Peak torque across all joints (N*m) */
  peak_torque?: number | null;
  /** Sum of absolute torques (N*m) */
  total_torque_magnitude?: number | null;
}

/**
 * Response model for body positioning. See issue #1179
 */
export interface BodyPositionResponse {
  /** Name of the positioned body */
  body_name: string;
  /** Applied position [x, y, z] */
  position: number[];
  /** Applied rotation [roll, pitch, yaw] */
  rotation: number[];
  /** Status message */
  status: string;
}

/**
 * Request model for updating body position in simulation. See issue #1179
 */
export interface BodyPositionUpdateRequest {
  /** Name of the body to reposition */
  body_name: string;
  /** New position [x, y, z] */
  position?: number[] | null;
  /** New rotation [roll, pitch, yaw] in radians */
  rotation?: number[] | null;
}

export interface Body_analyze_video_analyze_video_post {
  file: string;
}

export interface Body_analyze_video_api_analyze_video_post {
  file: string;
}

export interface Body_analyze_video_api_v1_analyze_video_post {
  file: string;
}

export interface Body_analyze_video_async_analyze_video_async_post {
  file: string;
}

export interface Body_analyze_video_async_api_analyze_video_async_post {
  file: string;
}

export interface Body_analyze_video_async_api_v1_analyze_video_async_post {
  file: string;
}

export interface Body_import_dataset_api_tools_data_explorer_import_post {
  file: string;
}

export interface Body_import_dataset_api_v1_tools_data_explorer_import_post {
  file: string;
}

export interface Body_import_dataset_tools_data_explorer_import_post {
  file: string;
}

export interface Body_import_session_v2_api_tools_launch_monitor_analytics_v2_import_post {
  file: string;
  options: string;
}

export interface Body_import_session_v2_api_v1_tools_launch_monitor_analytics_v2_import_post {
  file: string;
  options: string;
}

export interface Body_import_session_v2_tools_launch_monitor_analytics_v2_import_post {
  file: string;
  options: string;
}

export interface Body_import_source_scope_review_api_necromatcher_fits__fit_id__source_scope_reviews_post {
  file: string;
}

export interface Body_import_source_scope_review_api_v1_necromatcher_fits__fit_id__source_scope_reviews_post {
  file: string;
}

export interface Body_import_source_scope_review_necromatcher_fits__fit_id__source_scope_reviews_post {
  file: string;
}

export interface Body_preview_import_v2_api_tools_launch_monitor_analytics_v2_import_preview_post {
  file: string;
}

export interface Body_preview_import_v2_api_v1_tools_launch_monitor_analytics_v2_import_preview_post {
  file: string;
}

export interface Body_preview_import_v2_tools_launch_monitor_analytics_v2_import_preview_post {
  file: string;
}

export interface Body_upload_c3d_api_tools_motion_capture_upload_c3d_post {
  file: string;
}

export interface Body_upload_c3d_api_v1_tools_motion_capture_upload_c3d_post {
  file: string;
}

export interface Body_upload_c3d_tools_motion_capture_upload_c3d_post {
  file: string;
}

export interface BunkerCarryV1 {
  carry_m: number;
  verdict_status: string;
  band_m: number[] | null;
  band_reasons: string[];
}

export interface BunkerDeliveredV1 {
  effective_loft_deg: number;
  effective_marketed_bounce_deg: number;
  presentation_bounce_deg: number;
  aim_offset_deg: number;
}

/**
 * A candidate sole; ``None`` keeps the grind preset's value.
 */
export interface BunkerDesignV1 {
  name: string;
  grind_preset?: string | null;
  loft_deg?: number | null;
  marketed_bounce_deg?: number | null;
  sole_width_mm?: number | null;
  entry_height_mm?: number | null;
  leading_edge_radius_mm?: number | null;
  camber_area_mm2?: number | null;
  heel_relief_fraction?: number | null;
  toe_relief_fraction?: number | null;
}

/**
 * Existing adapter trace in metres, x forward, y left, z up.
 */
export interface BunkerFlightV1 {
  flight_m: [number, number, number][];
  rollout_m: [number, number, number][];
  carry_m: number;
  assumption: string;
}

/**
 * A completed job's record, naming the job and the request it answers.
 */
export interface BunkerJobResultV1 {
  job_id: string;
  input_digest: string;
  record: Record<string, unknown>;
}

/**
 * The state of one bunker job; ``result`` only when ``completed``.
 */
export interface BunkerJobStatusV1 {
  job_id: string;
  kind: "evaluate" | "compare";
  status: "pending" | "running" | "completed" | "failed" | "cancelled";
  progress_percent: number;
  shots_planned: number;
  input_digest: string;
  worker_active: boolean;
  error?: string | null;
  result?: BunkerJobResultV1 | null;
}

export interface BunkerObjectiveReportV1 {
  use: string;
  target_carry_m: number;
  tolerance_fraction: number;
  disposition: string;
  nominal_carry_m: number | null;
  degenerate: boolean;
  ranking_permitted: boolean;
  reason: string;
}

export interface BunkerObjectiveRequestEchoV1 {
  use: string;
  target_carry_m: number;
  tolerance_fraction: number;
}

/**
 * The model's :class:`CarryObjectiveStanding`, field for field.
 */
export interface BunkerObjectiveStandingV1 {
  disposition: string;
  reasons: string[];
  predictive: boolean;
}

/**
 * A carry-target playability objective and the use it is asked for.
 */
export interface BunkerObjectiveV1 {
  use: "exploratory" | "predictive";
  target_carry_m: number;
  tolerance_fraction: number;
}

export interface BunkerRankingV1 {
  available: boolean;
  unavailable_reason: string | null;
  shared_points: number;
  banded_verdict: string | null;
  separation_m: number | null;
  separated: boolean;
}

export interface BunkerRecordVerificationV1 {
  valid: boolean;
  schema_version: string;
  digest: string;
}

/**
 * The playing condition; ``None`` keeps the preset's firmness.
 */
export interface BunkerSandV1 {
  preset?: string | null;
  firmness_kg_per_cm2?: number | null;
}

export interface BunkerShotMetricsV1 {
  peak_force_n: number | null;
  impulse_n_s: number | null;
  entry_speed_mps: number | null;
  exit_speed_mps: number | null;
  max_depth_m: number | null;
  contact_duration_s: number | null;
  peak_inertial_fraction: number | null;
}

export interface BunkerSourceStampV1 {
  basis: string;
  source: string;
}

export interface BunkerSourcesV1 {
  model: string;
  sand: Record<string, BunkerSourceStampV1>;
  carry_band: string | null;
}

/**
 * The delivery; ``None`` keeps the workbench's splash-shot default.
 */
export interface BunkerSwingV1 {
  clubhead_speed_mps?: number | null;
  attack_angle_deg?: number | null;
  face_open_deg?: number | null;
  shaft_lean_deg?: number | null;
  entry_distance_behind_ball_m?: number | null;
  ball_depth_m?: number | null;
  dynamic_terms_active?: boolean | null;
}

export interface BunkerVerdictV1 {
  status: string;
  headline: string;
  caveats: string[];
  reasons: string[];
  reason_count: number;
}

/**
 * One A/B comparison of two differently named soles. ``objective``, when given, sets the target carry and window the ranking is judged against; omitted, the workbench defaults apply.
 */
export interface BunkerWorkbenchCompareRequestV1 {
  handedness: "right" | "left";
  left: BunkerDesignV1;
  right: BunkerDesignV1;
  sand?: BunkerSandV1;
  swing?: BunkerSwingV1;
  objective?: BunkerObjectiveV1 | null;
}

/**
 * The record returned for one A/B comparison; ``digest`` covers the rest. ``winner`` is ``None`` unless ``objective_standing.predictive``; a lead the bands show on an unqualified objective is ``exploratory_leader``.
 */
export interface BunkerWorkbenchComparisonV1 {
  schema_version: string;
  conventions: Record<string, unknown>;
  left: BunkerWorkbenchEvaluationV1;
  right: BunkerWorkbenchEvaluationV1;
  objective: BunkerObjectiveRequestEchoV1 | null;
  objective_standing: BunkerObjectiveStandingV1;
  ranking: BunkerRankingV1;
  predictive: boolean;
  winner: string | null;
  exploratory_leader: string | null;
  verdict_statement: string;
  digest: string;
}

/**
 * The record returned for one evaluation; ``digest`` covers the rest.
 */
export interface BunkerWorkbenchEvaluationV1 {
  schema_version: string;
  conventions: Record<string, unknown>;
  inputs: Record<string, unknown>;
  tier: string;
  tier_model: string;
  verdict: BunkerVerdictV1;
  stamp: string;
  refused: boolean;
  shot: BunkerShotMetricsV1;
  delivered: BunkerDeliveredV1;
  carry: BunkerCarryV1 | null;
  flight?: BunkerFlightV1 | null;
  unavailable: string[];
  sources: BunkerSourcesV1;
  objective: BunkerObjectiveReportV1 | null;
  predictive: boolean;
  digest: string;
}

/**
 * One bounded nominal evaluation.
 */
export interface BunkerWorkbenchRequestV1 {
  handedness: "right" | "left";
  design: BunkerDesignV1;
  sand?: BunkerSandV1;
  swing?: BunkerSwingV1;
  objective?: BunkerObjectiveV1 | null;
}

/**
 * Metadata extracted from an uploaded C3D file. Marker positions are converted to meters server-side by the motion pipeline's ``C3DAdapter`` so the web visualizer never has to guess mm-vs-m scaling.
 */
export interface C3DUploadResponse {
  recording_name: string;
  marker_names: string[];
  frame_rate: number;
  total_frames: number;
  duration_seconds: number;
  /** POINT units declared in the file ('' when absent) */
  native_units: string;
  /** Units of the stored marker positions */
  converted_units: string;
  /** Tracked-motion result when ``run_pipeline=true`` was requested; None when the upload was playback-only */
  pipeline?: PipelineResponse | null;
}

/**
 * Response model for enumerating available camera presets. See issue #7452
 */
export interface CameraPresetListResponse {
  /** Available camera presets with their view vectors */
  presets: CameraPresetResponse[];
}

/**
 * Request model for camera preset selection. Preconditions: - preset must be a known camera preset See issue #1202
 */
export interface CameraPresetRequest {
  /** Camera preset (side, front, top, follow_ball, follow_club) */
  preset: string;
}

/**
 * Response model for camera preset application. See issue #1202
 */
export interface CameraPresetResponse {
  /** Applied camera preset */
  preset: string;
  /** Camera position [x, y, z] */
  position: number[];
  /** Camera look-at target [x, y, z] */
  target: number[];
  /** Camera up vector [x, y, z] */
  up: number[];
}

export interface CancelShotRequest {
  prepared_shot_id: string;
}

/**
 * Request model for counterfactual fork rollout on candidate session.
 */
export interface CandidateCounterfactualRequest {
  /** Frame index to initiate intervention fork */
  fork_frame_idx: number;
  /** Counterfactual intervention strategy */
  strategy: string;
  /** Number of frames to roll forward (defaults to remainder of session) */
  duration_frames?: number | null;
}

/**
 * Availability report for one canonical-core workspace.
 */
export interface CanonicalCoreStatus {
  /** Registry id, e.g. canonical_core_estimation */
  tool_id: string;
  /** Workspace mode: estimation or comparison */
  mode: string;
  /** Human-readable workspace name */
  name: string;
  /** Workspace description from the registry */
  description: string;
  /** React route that renders this workspace */
  web_route: string;
  /** Capability tags declared by the registry descriptor */
  capabilities?: string[];
  /** True once a compute service backs this workspace */
  available: boolean;
  /** Why the workspace is unavailable; empty when available */
  reason: string;
  /** Actionable guidance for the user; empty when available */
  next_step: string;
}

/**
 * Availability report for every canonical-core workspace.
 */
export interface CanonicalCoreStatusList {
  workspaces?: CanonicalCoreStatus[];
}

/**
 * Response model for a single capability level.
 */
export interface CapabilityLevelResponse {
  /** Capability name */
  name: string;
  /** Support level: full, partial, or none */
  level: "full" | "partial" | "none";
  /** Whether capability is available */
  supported: boolean;
}

/**
 * Counts of capabilities per support level (issue #7447). Typed (rather than ``dict[str, int]``) so the generated TypeScript contract exposes the exact keys the UI reads.
 */
export interface CapabilitySummaryResponse {
  /** Number of fully supported capabilities */
  full: number;
  /** Number of partially supported capabilities */
  partial: number;
  /** Number of unsupported capabilities */
  none: number;
}

/**
 * Request to start a capture session.
 */
export interface CaptureSessionRequest {
  /** Capture source: c3d, openpose, mediapipe */
  source_type: string;
  /** Target frame rate */
  frame_rate: number;
}

/**
 * Response after starting/stopping a capture session.
 */
export interface CaptureSessionResponse {
  session_id: string;
  status: string;
  source_type: string;
  message: string;
}

/**
 * Available motion capture source.
 */
export interface CaptureSource {
  id: string;
  name: string;
  /** c3d, openpose, or mediapipe */
  type: string;
  available: boolean;
  /** Why the source is unavailable (None when available) */
  reason?: string | null;
  description: string;
}

/**
 * Appearance picks, optionally bound to a compiled character spec. ``character``, when given, is compiled the same way as ``/character-builder/build`` and its spec hash is stamped onto the returned appearance document as ``spec_sha256``.
 */
export interface CharacterAppearanceRequest {
  /** Optional character spec to bind spec_sha256 to */
  character?: CharacterSpecRequest | null;
  /** Skin tone material name */
  skin_tone?: string | null;
  /** Clothing preset name */
  clothing?: string | null;
  /** Club finish material name */
  club_finish?: string | null;
  /** 'none', 'hair' or 'cap' */
  headwear?: string | null;
  /** Hair/cap material name override */
  headwear_material?: string | null;
  /** Ground material name */
  ground_material?: string | null;
  /** Custom skin colour #rrggbb */
  skin_color?: string | null;
  /** Custom hair colour #rrggbb */
  hair_color?: string | null;
  /** Custom shirt colour #rrggbb */
  top_color?: string | null;
  /** Custom trousers/shorts colour #rrggbb */
  bottom_color?: string | null;
  /** Golf glove by role; the lead hand is the left of a right-hander */
  glove?: "none" | "lead" | "trail" | "both" | null;
  /** Lead thumb offset, degrees (picture only) */
  grip_thumb_offset_deg?: number | null;
  /** Both-hand roll offset, degrees (picture only) */
  grip_strength_deg?: number | null;
  /** Lead-hand roll offset, degrees (picture only) */
  lead_roll_offset_deg?: number | null;
  /** Trail-hand roll offset, degrees (picture only) */
  trail_roll_offset_deg?: number | null;
  /** Appearance document name (letters, digits, '_' or '-') */
  name?: string | null;
}

/**
 * Request model for Character Builder URDF generation. Preconditions: - height_m must be in [1.5, 2.1] - mass_kg must be in [40, 150] - build_type must be athletic, average, heavy, or slim
 */
export interface CharacterBuilderRequest {
  /** Height in meters */
  height_m: number;
  /** Weight in kilograms */
  mass_kg: number;
  /** Build type */
  build_type: string;
}

/**
 * Request for the spec-native character builder (CMB-3, #11654). ``preset`` selects a shipped character preset as the base; any other field overrides that base (or the defaults when no preset is given). Bounds mirror ``spec_params.PARAMETER_RANGES``; the service re-validates.
 */
export interface CharacterSpecRequest {
  /** Character preset id */
  preset?: string | null;
  stature_m?: number | null;
  mass_kg?: number | null;
  trunk_scale?: number | null;
  arm_scale?: number | null;
  shoulder_scale?: number | null;
  grip_roll_deg?: number | null;
  /** driver or iron7 */
  club?: string | null;
}

export interface ClaimsV2 {
  vendor_comparison: "descriptive" | "matched_agreement";
  device_emulation: boolean;
  device_certification: boolean;
  causal_inference: boolean;
}

/**
 * Per-frame grip and club-head pixels for the WP-2 swing tempo (#16390). Carries detector keypoints only; raw video is never accepted here.
 */
export interface ClubTempoRequest {
  /** (frames, 2) image pixels; null marks an unobserved coordinate */
  grip_px: ((number | null)[])[];
  /** (frames, 2) image pixels; null marks an unobserved coordinate */
  head_px: ((number | null)[])[];
  /** (frames,) club detector confidence in [0, 1] */
  confidence: number[];
  fps: number;
  /** Detector identity, provenance-screened */
  source_model_id: string;
  min_confidence: number;
}

/**
 * Image-plane swing tempo: ``model_scenario``, never a measurement (ADR 0041).
 */
export interface ClubTempoResponse {
  pipeline: string;
  scope: string;
  provenance_tag: string;
  authoritative: boolean;
  frames: number;
  /** Frames the shaft tracker accepted */
  frames_observed: number;
  /** First backswing frame above 20 % of peak shaft speed; later than the true takeaway */
  start_frame: number;
  transition_frame: number;
  /** Frame of peak image-plane head speed */
  impact_frame: number;
  backswing_s: number;
  downswing_s: number;
  /** backswing_s / downswing_s */
  tempo_ratio: number;
}

/**
 * Bounded inline records and the PyQt Monitor Comparison tab's inputs. Mirrors ``_ComparisonParams`` from ``src/tools/launch_monitor_analytics/gui.py`` (``_read_comparison_params``): ``match_column`` is ``None`` when the Monitor Comparison tab's "Matched-Shot Column" combo reads "(unmatched)" (``_build_comparison_tab``), and an empty ``reference_monitor`` (the combo's blank state, ``currentText() or None``) is treated the same as ``None``, so the API and desktop paths accept identical inputs for :func:`compare_monitors`.
 */
export interface ComparisonPayloadV2 {
  records: Record<string, unknown>[];
  metric: string;
  match_column?: string | null;
  reference_monitor?: string | null;
}

export interface ConfidenceIntervalV1 {
  lower: number;
  upper: number;
  level: number;
  method: string;
}

/**
 * Request body for deterministic contraction-rate estimation.
 */
export interface ContractionEstimateRequest {
  decay_rate: number;
  dimension: number;
  horizon: number;
  n_steps: number;
  n_trials: number;
  perturbation_scale: number;
}

/**
 * Response model for control features registry data. See issue #1209
 */
export interface ControlFeaturesResponse {
  /** Engine class name */
  engine: string;
  /** Total registered features */
  total_features: number;
  /** Available on this engine */
  available_features: number;
  /** Feature categories with counts */
  categories: Record<string, unknown>[];
  /** Feature descriptors */
  features: Record<string, unknown>[];
}

/**
 * Request model for setting control state.
 */
export interface ControlStateRequest {
  /** Control strategy */
  strategy: string;
  /** Direct torque values */
  torques?: number[] | null;
  /** Joint index for single-joint control */
  joint_index?: number | null;
  /** Torque for single joint */
  joint_torque?: number | null;
  /** Proportional gain */
  kp?: number | null;
  /** Derivative gain */
  kd?: number | null;
  /** Integral gain */
  ki?: number | null;
  /** Target positions */
  target_positions?: number[] | null;
  /** Target velocities */
  target_velocities?: number[] | null;
}

/**
 * Explicit orientation representation and Euler conventions.
 */
export interface ConversionRequest {
  values: unknown[];
  source_representation: string;
  target_representation: string;
  source_sequence: string;
  target_sequence: string;
  source_degrees: boolean;
  target_degrees: boolean;
}

/**
 * Counter-torque explorer settings (#14469); the core checks the ranges.
 */
export interface CounterTorqueRequest {
  /** In-plane grip preload couple (N m) */
  preload_nm: number;
  /** Off-plane preload couple (N m) */
  off_preload_nm: number;
  /** Hand-noise scale (0 = none) */
  noise_scale: number;
  /** Gust pulse strength (N m) */
  gust_impulse_nm: number;
  /** Shaft lie angle (deg) */
  lie_deg: number;
  /** Putter head: a key of /putter-presets (#14461) */
  putter: string;
  /** Intervals over the stroke */
  n_points: number;
}

/**
 * Stroke series of the core couple model, one list per sample field.
 */
export interface CounterTorqueResponse {
  putter_name: string;
  samples: Record<string, number[]>;
}

/**
 * Request model for counterfactual / induced-acceleration analysis. Preconditions: - kind must be a known counterfactual kind (see ``src.shared.python.analysis.orchestrator`` — single source). See issue #7450.
 */
export interface CounterfactualRequest {
  /** Counterfactual kind: 'ztcf' / 'zvcf' (counterfactual accelerations) or 'gravity' / 'drift' / 'control' / 'total' (induced accelerations) */
  kind: string;
  /** When true and no counterfactual data is stored yet, replay the recorded frames through the engine (expensive) */
  run_post_hoc: boolean;
  /** Optional simulation run ID to analyze. If omitted, uses active/latest run. */
  run_id?: string | null;
}

export interface CourseStateColumnsV1 {
  lie_column: string;
  context_column: string;
  target_column: string;
  distance_column: string;
  distance_unit: "yd" | "m";
}

export interface CourseStateValueV1 {
  lie: string;
  context: string;
  target: string;
  distance_yards: number;
}

/**
 * Row and player exclusions used by a selected-pair analysis.
 */
export interface CovariationMissingnessV1 {
  input_row_count: number;
  pairwise_complete_row_count: number;
  missing_by_variable: Record<string, number>;
  non_numeric_by_variable: Record<string, number>;
  non_finite_by_variable: Record<string, number>;
  excluded_by_reason: Record<string, number>;
  eligible_player_count: number;
  excluded_player_count_by_reason: Record<string, number>;
  policy: "pairwise";
}

/**
 * One deterministically ranked pair from an exploratory scan.
 */
export interface CovariationPairRankV1 {
  rank: number;
  state: "available" | "unavailable";
  reason_code?: "insufficient_eligible_players" | null;
  x_column: string;
  y_column: string;
  x_unit: MetricUnitsV2;
  y_unit: MetricUnitsV2;
  random_effect_r?: number | null;
  fixed_effect_r?: number | null;
  within_player_r?: number | null;
  between_player_r?: number | null;
  contributor_count: number;
  total_sample_count: number;
  input_row_count: number;
  pairwise_complete_row_count: number;
  excluded_row_count: number;
  i_squared_pct?: number | null;
  direction_consistency?: number | null;
}

/**
 * Named uncertainty methods and their scientific limits.
 */
export interface CovariationUncertaintyV1 {
  confidence_level: number;
  per_player_interval: "fisher-z";
  pooled_interval: "fisher-z-unclustered";
  within_player_interval: "unavailable-clustered";
  between_player_interval: "fisher-z-above-min-groups";
  between_player_interval_min_groups: number;
  fixed_effect_method: "inverse-variance-fisher-z";
  random_effect_method: "dersimonian-laird-fisher-z";
  assumptions: string[];
}

/**
 * Request to create a terrain environment.
 */
export interface CreateEnvironmentRequest {
  /** Preset name (putting_green, fairway, driving_range, etc.) */
  preset: string;
  /** Override width (meters) */
  width?: number | null;
  /** Override length (meters) */
  length?: number | null;
  /** Slope angle (degrees) */
  slope_angle_deg: number;
  /** Slope direction (degrees) */
  slope_direction_deg: number;
}

export interface CreateSessionRequest {
  destination_id: string;
  session_id: string;
  config?: Record<string, unknown> | null;
}

/**
 * Perturbation study configuration. All fields match ``CrossEngineSimConfig`` from the service layer.
 */
export interface CrossEnginePerturbationConfig {
  /** Simulation horizon (seconds) */
  t_end: number;
  /** Integration timestep (seconds) */
  dt: number;
  /** Perturbation amplitude */
  noise_amplitude: number;
  /** Number of perturbation trials */
  n_trials: number;
  /** Random seed for reproducibility */
  seed: number;
}

/**
 * Request body for POST /analysis/cross-engine.
 */
export interface CrossEngineStudyRequest {
  /** Engine names to compare; each must be a recognised engine. */
  engines?: string[];
  config: CrossEnginePerturbationConfig;
  /** When false, the study fails instead of silently running a 2-DOF stub for a requested engine whose real backend is unavailable (#8817). Either way the result declares each engine's backend ('real' or 'stub_2dof') and lists 'stubbed_engines'. */
  allow_stub_substitution: boolean;
}

/**
 * Request model for data export. Preconditions: - format must be csv or json See issue #1203
 */
export interface DataExportRequest {
  /** Export format (csv, json) */
  format: string;
  /** Include metrics data */
  include_metrics: boolean;
  /** Include time series */
  include_time_series: boolean;
  /** Optional time range [start, end] in seconds */
  time_range?: number[] | null;
}

/**
 * Commit-addressable authority for the analyzed dataset.
 */
export interface DatasetAuthorityV2 {
  dataset_id: string;
  repository?: string | null;
  commit?: string | null;
  dataset_path?: string | null;
  manifest_sha256?: string | null;
}

/**
 * A single dataset-generation parameter, described for the UI. Mirrors the ``DatasetControl`` interface in ``ui/src/api/useDatasetGenerator.ts``.
 */
export interface DatasetControl {
  /** Field name on DatasetGenerationRequest */
  id: string;
  /** Human-readable label */
  name: string;
  /** Widget type: select, range, or text */
  type: string;
  /** Default value */
  value: unknown;
  /** Choices for select */
  options?: string[] | null;
  /** Minimum for range widgets */
  min?: number | null;
  /** Maximum for range widgets */
  max?: number | null;
  /** Step for range widgets */
  step?: number | null;
}

/**
 * Response for the dataset generation control catalog.
 */
export interface DatasetControlListResponse {
  controls: DatasetControl[];
}

/**
 * Request to filter dataset rows.
 */
export interface DatasetFilterRequest {
  /** Column name to filter on */
  column: string;
  /** Filter operator: eq, ne, gt, lt, gte, lte, contains */
  operator: "eq" | "ne" | "gt" | "lt" | "gte" | "lte" | "contains";
  /** Filter value (string-encoded) */
  value: string;
  limit: number;
}

/**
 * Request model for dataset generation.
 */
export interface DatasetGenerationRequest {
  /** Number of simulation runs */
  num_samples: number;
  /** Duration per simulation (seconds) */
  duration: number;
  /** Simulation timestep */
  timestep: number;
  /** Random seed for reproducibility */
  seed: number;
  /** Randomize initial positions */
  vary_positions: boolean;
  /** Randomize initial velocities */
  vary_velocities: boolean;
  /** Record inertia matrices */
  record_mass_matrix: boolean;
  /** Record bias/gravity forces */
  record_dynamics: boolean;
  /** Record drift/control decomposition */
  record_drift_control: boolean;
  /** Export format (hdf5, sqlite, csv) */
  export_format: string;
  /** Output path */
  output_path: string;
}

/**
 * Response model for dataset generation. Carries the backend generation status along with the metadata fields expected by the UI GenerateResult contract (issue #12967).
 */
export interface DatasetGenerationResponse {
  status: string;
  /** Unique opaque dataset identifier */
  dataset_id: string;
  /** Human-readable dataset name */
  name: string;
  /** Total row/frame count across all samples */
  rows: number;
  /** Recorded column/channel names */
  columns: string[];
  /** ISO 8601 creation timestamp */
  created_at: string;
  /** Number of simulation samples */
  num_samples: number;
  /** Total frames across all samples */
  total_frames: number;
  /** Filesystem path of the export */
  export_path: string;
  /** Export format identifier */
  export_format: string;
}

/**
 * Information about a discovered dataset file.
 */
export interface DatasetInfo {
  dataset_id?: string | null;
  name: string;
  path: string;
  format: string;
  size_bytes: number;
  columns?: string[];
}

/**
 * A private-data job request containing no inline observations.
 */
export interface DatasetJobRequestV1 {
  contract_version: "launch-monitor-dataset-job/1.0.0";
  dataset: DatasetReferenceV1;
  operation: DatasetOperationV1;
}

/**
 * Bounded page of aggregate or source-backing records, never shot rows.
 */
export interface DatasetJobResultPageV1 {
  contract_version: "launch-monitor-dataset-job/1.0.0";
  job_id: string;
  offset: number;
  limit: number;
  total_items: number;
  next_offset?: number | null;
  items: Record<string, unknown>[];
}

/**
 * Data-free state and aggregate counts for one server-side job.
 */
export interface DatasetJobStatusV1 {
  contract_version: "launch-monitor-dataset-job/1.0.0";
  job_id: string;
  status: "queued" | "running" | "completed" | "unavailable" | "failed";
  submitted_at_utc: string;
  completed_at_utc?: string | null;
  input_row_count: number;
  result_item_count: number;
  unavailable?: DatasetUnavailableStateV1 | null;
}

/**
 * Response listing available datasets. ``total`` reports the number of entries returned in this (paginated) page, preserving the historical field semantics. ``offset``/``limit`` echo the pagination window and ``truncated`` flags when the on-disk scan hit the hard cap and more files may exist beyond the returned page (#7740 H).
 */
export interface DatasetListResponse {
  datasets: DatasetInfo[];
  total: number;
  search_dir: string;
  offset: number;
  limit: number;
  truncated: boolean;
}

/**
 * Allow-listed aggregate operation; arbitrary query text is forbidden.
 */
export interface DatasetOperationV1 {
  kind: "source_summary" | "metric_summary" | "correlation";
  metrics: string[];
  group_by?: "source_id" | "monitor" | "club" | null;
  minimum_group_rows: number;
}

/**
 * Response with a preview of dataset contents.
 */
export interface DatasetPreviewResponse {
  name: string;
  columns: string[];
  rows: Record<string, unknown>[];
  total_rows: number;
  format: string;
}

/**
 * Content-addressed reference to one authorized authority checkout.
 */
export interface DatasetReferenceV1 {
  root_id: string;
  repository: string;
  commit: string;
  manifest_sha256: string;
  content_sha256: string;
  expected_row_count: number;
}

/**
 * Paginated rows from durable dataset storage (issue #6991).
 */
export interface DatasetRowsResponse {
  dataset_id: string;
  columns: string[];
  rows: Record<string, unknown>[];
  offset: number;
  limit: number;
  total_rows: number;
}

/**
 * Response with summary statistics for a dataset.
 */
export interface DatasetStatsResponse {
  name: string;
  columns: string[];
  row_count: number;
  stats: Record<string, Record<string, number | null>>;
}

/**
 * Data-free reason that an immutable reference cannot be used.
 */
export interface DatasetUnavailableStateV1 {
  code: "root_not_authorized" | "authority_unavailable" | "repository_mismatch" | "commit_mismatch" | "manifest_mismatch" | "content_mismatch" | "row_count_mismatch" | "backing_manifest_mismatch" | "dependency_unavailable" | "operation_unavailable" | "internal_execution_error";
  message: string;
  retryable: boolean;
}

export interface DestinationInfo {
  destination_id: string;
  name: string;
  description: string;
  is_connected: boolean;
  capabilities: Record<string, unknown>;
}

export interface DestinationsResponse {
  destinations: DestinationInfo[];
}

export interface DisarmShotRequest {
  prepared_shot_id: string;
}

/**
 * Bounded inline records and the PyQt Dispersion tab's widget-derived inputs. Mirrors ``_DispersionParams`` from ``src/tools/launch_monitor_analytics/gui.py`` (``_read_dispersion_params``): ``group_column`` is ``None`` when the Dispersion tab's "Group By" combo box reads "(all shots)" (``_build_dispersion_tab``), so the API and desktop paths accept identical inputs for :func:`analyze_dispersion`.
 */
export interface DispersionPayloadV2 {
  records: Record<string, unknown>[];
  forward: string;
  lateral: string;
  group_column?: "monitor_vendor" | "session_id" | "club" | null;
}

/**
 * Renderer options; science remains in the shared calculation layer.
 */
export interface DisplayRequest {
  result: Record<string, unknown>;
  selected?: string[] | null;
  angle_unit: "deg" | "rad";
}

/**
 * One SI-to-display conversion: display value = SI value * factor.
 */
export interface DisplayUnitResponse {
  factor: number;
  suffix: string;
}

/**
 * The shared display-unit table per unit system (#14646).
 */
export interface DisplayUnitsResponse {
  systems: Record<string, Record<string, DisplayUnitResponse>>;
}

/**
 * One declared disturbance (mirrors ``DisturbanceSpec``; NSX-99, #12728).
 */
export interface DisturbanceModel {
  name: string;
  stage: string;
  channels: string[];
  units: string;
  covariance: number[][];
  spectrum?: string | null;
  persistent: boolean;
  bandwidth_hz?: number | null;
  band_hz?: [number, number] | null;
  signal_gain?: number[] | null;
  signal_bounds?: [number, number][] | null;
}

/**
 * Request body for realized drift-to-input ratio analysis.
 */
export interface DriftControlRatioRequest {
  drift_generalized_force: number[][];
  control_generalized_force: number[][];
  epsilon: number;
}

/**
 * Response model for engine capabilities. See issue #1204
 */
export interface EngineCapabilitiesResponse {
  /** Engine identifier */
  engine_name: string;
  /** Engine type enum value */
  engine_type: string;
  /** All capabilities with support levels */
  capabilities: CapabilityLevelResponse[];
  /** Counts: full, partial, none */
  summary: CapabilitySummaryResponse;
}

export interface EngineListResponse {
  engines: EngineStatusResponse[];
  mode: string;
}

/**
 * Response for ``POST /engines/{engine_name}/load`` (lazy-loading UI).
 */
export interface EngineLoadResponse {
  /** Load status, e.g. 'loaded' */
  status: string;
  /** Engine name that was loaded */
  engine: string;
  /** Engine version if known */
  version?: string | null;
  /** Engine capability tags */
  capabilities?: string[];
  /** Human-readable status message */
  message?: string | null;
}

/**
 * Response for ``GET /engines/{engine_name}/probe`` (lazy-loading UI).
 */
export interface EngineProbeResponse {
  /** Whether the engine is available */
  available: boolean;
  /** Engine version if available */
  version?: string | null;
  /** Engine capability tags */
  capabilities?: string[];
  /** Probe failure detail */
  error?: string | null;
}

/**
 * Response model for engine status.
 */
export interface EngineStatusResponse {
  /** Engine name identifier */
  name: string;
  /** Whether engine is available */
  available: boolean;
  /** Whether engine is currently loaded */
  loaded: boolean;
  /** Engine version if available */
  version?: string | null;
  /** Engine capabilities */
  capabilities?: string[];
  /** Engine type identifier (deprecated) */
  engine_type: string;
  /** Current status */
  status: string;
  /** Whether engine is available (deprecated) */
  is_available: boolean;
  /** Engine description */
  description: string;
}

/**
 * An available environment preset.
 */
export interface EnvironmentPreset {
  /** Preset identifier */
  name: string;
  /** Human-readable description */
  description: string;
  /** Terrain types in this environment */
  terrain_types: string[];
  /** Width in meters */
  width_m: number;
  /** Length in meters */
  length_m: number;
}

export interface EstimateSummaryV1 {
  count: number;
  mean?: number | null;
  standard_deviation?: number | null;
  standard_error?: number | null;
  confidence_interval?: ConfidenceIntervalV1 | null;
}

export interface ExcludedRowV1 {
  source_index: number;
  shot_id?: string | null;
  reason_code: "missing_course_state" | "invalid_distance" | "outside_baseline";
  message: string;
}

export interface ExclusionSummaryV1 {
  input_row_count: number;
  included_row_count: number;
  total_excluded: number;
  by_reason: Record<string, number>;
}

/**
 * Hash-verified expected-strokes benchmark and publication metadata.
 */
export interface ExpectedStrokesBaselineV2 {
  contract_version: "launch-monitor-strokes-gained-baseline/2.0.0";
  baseline_id: string;
  version: string;
  source_url: string;
  license: string;
  table_sha256: string;
  states: ExpectedStrokesStateV2[];
}

/**
 * One benchmark point for an explicit target-aware course state.
 */
export interface ExpectedStrokesStateV2 {
  lie: string;
  context: string;
  target: string;
  distance_yards: number;
  expected_strokes: number;
  standard_error?: number | null;
}

/**
 * Request model for executing a control feature.
 */
export interface FeatureExecuteRequest {
  /** Feature method name */
  feature_name: string;
  /** Feature arguments */
  args?: Record<string, unknown>;
}

/**
 * Pydantic mirror of :class:`FeatureReport` for the OpenAPI schema.
 */
export interface FeatureReportModel {
  name: string;
  display_name: string;
  available: boolean;
  version?: string | null;
  tier: string;
  docker_stage?: string | null;
  install_channel: string;
  install_command: string;
  pip_extra?: string | null;
  approx_size_mb: number;
  message: string;
  missing?: string[];
  depends_on?: string[];
}

/**
 * How to render one input; ``order`` is unique within its group.
 */
export interface FieldHint {
  control: "number" | "slider" | "select" | "toggle" | "text" | "file" | "vector3";
  unit?: string | null;
  group?: string | null;
  order: number;
  help?: string | null;
}

/**
 * Serialized form of one :class:`FilterRule`. ``operator`` is restricted to the operators :class:`FilterRule` accepts; ``value`` is the raw text the desktop filter table's value cell holds (``_filter_rules``), passed through verbatim.
 */
export interface FilterRulePayload {
  column: string;
  operator: "eq" | "ne" | "lt" | "le" | "gt" | "ge" | "contains" | "in";
  value: string;
}

/**
 * Serialized form of :class:`FlexibleAnalysisRequest`.
 */
export interface FlexibleAnalysisPayload {
  outcome: string;
  predictors: string[];
  analysis_mode: "correlation" | "regression" | "comprehensive";
  correlation_method: "pearson" | "spearman" | "kendall";
  missing_policy: "pairwise" | "listwise" | "fail";
  group_by?: string | null;
  confidence_level: number;
  min_samples: number;
  allow_aggregate: boolean;
}

/**
 * Metadata describing one registered ball-flight model.
 */
export interface FlightModelInfo {
  key: FlightModelType;
  name: string;
  description: string;
  reference: string;
}

/**
 * Enumeration of every flight model in :class:`FlightModelRegistry`.
 */
export interface FlightModelListResponse {
  models: FlightModelInfo[];
}

/**
 * Available ball flight physics models.
 */
export type FlightModelType = "waterloo_penner" | "macdonald_hanzely" | "nathan" | "ballantyne" | "jcole" | "rospie_dl" | "charry_l3";

/**
 * Opt-in force/torque layer for a video export; off unless ``enabled``.
 */
export interface ForceLayerRequest {
  enabled: boolean;
  kinds?: WrenchKind[];
  scale: number;
  segment_shading: boolean;
}

/**
 * Request model for enabling/configuring force/torque overlays. Preconditions: - force_types must each be a known force type - scale_factor must be positive See issue #1199
 */
export interface ForceOverlayRequest {
  /** Whether overlays are visible */
  enabled: boolean;
  /** Which force types to display */
  force_types?: string[];
  /** Arrow length scaling factor */
  scale_factor: number;
  /** Color-code arrows by magnitude */
  color_by_magnitude: boolean;
  /** Only show forces on these bodies (None = all) */
  body_filter?: string[] | null;
  /** Show magnitude labels */
  show_labels: boolean;
  /** Arrow scaling: fixed, body_weight or peak */
  scale_mode: "fixed" | "body_weight" | "peak";
  /** Body weight (N) for body_weight; series peak (N) for peak */
  reference_force_n?: number | null;
  /** Arrow length (m) for one reference force */
  reference_length_m: number;
  /** Per-WrenchKind length multipliers */
  kind_scale?: Record<string, number> | null;
  /** Enabled overlay groups (None = defaults) */
  groups?: string[] | null;
}

/**
 * Response model for force/torque overlay data. See issues #1199, #11307 (FTO-22).
 */
export interface ForceOverlayResponse {
  /** Current simulation time */
  sim_time: number;
  /** Serialized GlyphSet (glyph-set-v1) drawing payload */
  glyphs?: Record<string, unknown> | null;
  /** Serialized ForceTorqueFrame (force-torque-frame-v1) physics inspection payload */
  frame?: Record<string, unknown> | null;
  /** Explanation if force overlays are unavailable, or None if available */
  unavailable_reason?: string | null;
  /** Sum of all force magnitudes */
  total_force_magnitude: number;
  /** Sum of all torque magnitudes */
  total_torque_magnitude: number;
  /** Current overlay configuration */
  overlay_config?: Record<string, unknown>;
}

/**
 * Response model for force/torque vector data. Postconditions: - vectors list may be empty if no forces computed See issue #1209
 */
export interface ForceVectorResponse {
  /** Current simulation time */
  sim_time: number;
  /** Gravity force vector g(q) */
  gravity_forces?: number[] | null;
  /** Ground reaction forces */
  contact_forces?: number[] | null;
  /** Currently applied torques */
  applied_torques: number[];
  /** Bias forces C(q,v) + g(q) */
  bias_forces?: number[] | null;
}

/**
 * Golfer preset description and initial physical parameters.
 */
export interface GolferPresetInfo {
  /** Human-readable preset name */
  name: string;
  /** Lumped arm mass in kg */
  arm_mass_kg: number;
  /** Equivalent shaft mass in kg */
  shaft_mass_kg: number;
  /** Equivalent head mass in kg */
  clubhead_mass_kg: number;
  /** Arm length hub-to-hands in m */
  arm_length_m: number;
  /** Club length hands-to-head in m */
  club_length_m: number;
  /** Arm angle at top of backswing in rad */
  top_arm_angle_rad: number;
  /** Wrist cock at top of backswing in rad */
  top_wrist_cock_rad: number;
  /** Default downswing duration in s */
  duration_s: number;
  /** Default peak hub torque in N*m */
  hub_torque_nm: number;
  /** Default peak wrist torque in N*m */
  wrist_torque_nm: number;
  /** Default collocation node count */
  node_count: number;
}

/**
 * Response with slope contour data for visualization.
 */
export interface GreenContourResponse {
  width: number;
  height: number;
  grid_x: number[][];
  grid_y: number[][];
  elevations: number[][];
  hole_position: number[];
}

export type GreenPresetName = "flat_practice" | "undulating_championship" | "severe_slopes" | "tiered";

/**
 * Request for green reading between ball and target.
 */
export interface GreenReadingRequest {
  /** Ball X position [m] */
  ball_x: number;
  /** Ball Y position [m] */
  ball_y: number;
  /** Target X position [m] */
  target_x: number;
  /** Target Y position [m] */
  target_y: number;
  /** Green width [m] */
  green_width: number;
  /** Green height [m] */
  green_height: number;
  stimp_rating: number;
  green?: GreenShapeRequest;
}

/**
 * Response with green reading data.
 */
export interface GreenReadingResponse {
  /** Roll model behind the recommended speed (ADR-0045 F1) */
  roll_model: string;
  distance: number;
  total_break: number;
  recommended_speed: number;
  aim_point: number[];
  /** Putter heading that plays the read, CCW from +x [deg] (#14465) */
  aim_heading_deg: number;
  /** Whether the solved putt drops */
  holed: boolean;
  /** Whether the heading solve converged */
  converged: boolean;
  elevations: number[];
  slopes: number[][];
}

/**
 * The green's shape (#14463): a named preset, or slope, tier and bumps. A ``preset`` replaces every other field with that preset's shape.
 */
export interface GreenShapeRequest {
  /** GET /green-presets */
  preset?: GreenPresetName | null;
  grade_percent: number;
  /** Falls toward */
  aspect_deg: number;
  bump_height_m: number;
  bump_length_m: number;
  tier_height_m: number;
  tier_width_m: number;
  seed: number;
}

/**
 * Use a cached recording and an optional zero-based reference sample.
 */
export interface GripRelativeRequest {
  recording_name: string;
  reference?: number | null;
}

/**
 * Grip picks for a character: physical ones make a new model revision. Golf words: ``preset`` is the grip strength; the ``*_shaft_rotation`` values turn a hand about the shaft (positive is stronger); the ``*_palm_diagonal`` values set where the shaft crosses the palm; the ``*_set_angle`` values the angle at the wrist; ``lead_below_butt`` and ``hand_spacing`` are metres; ``grip_style`` selects the physical contact topology (HRG-GS-G1). ``grip_thumb_offset_deg``, ``grip_strength_deg``, ``lead_roll_offset_deg`` and ``trail_roll_offset_deg`` are picture-only.
 */
export interface GripRevisionRequest {
  character?: CharacterSpecRequest | null;
  preset?: "weak" | "neutral" | "strong" | "palmer_overlap" | "woods_interlock" | "ten_finger" | null;
  lead_shaft_rotation?: number | null;
  trail_shaft_rotation?: number | null;
  lead_palm_diagonal?: number | null;
  trail_palm_diagonal?: number | null;
  lead_set_angle?: number | null;
  trail_set_angle?: number | null;
  lead_below_butt?: number | null;
  hand_spacing?: number | null;
  grip_style?: "overlap" | "interlock" | "ten_finger" | null;
  grip_thumb_offset_deg?: number | null;
  grip_strength_deg?: number | null;
  lead_roll_offset_deg?: number | null;
  trail_roll_offset_deg?: number | null;
}

/**
 * Per-hand grip force, net force and midpoint couple time series (GCV-10, #11716).
 */
export interface GripWrenchResponse {
  run_id?: string | null;
  engine?: string | null;
  /** False when no grip data exists */
  available: boolean;
  /** Why the series is unavailable */
  reason?: string | null;
  time_s?: number[];
  /** How the left/right split was obtained */
  split_method: string;
  split_method_by_sample?: string[];
  unavailable_reasons?: string[];
  events?: Record<string, number>;
  units?: Record<string, string>;
  labels?: Record<string, string>;
  /** Per-trace x/y/z/magnitude lists; null marks unavailable samples */
  traces?: Record<string, Record<string, (number | null)[]>>;
}

/**
 * Per-foot and net ground reaction time series on the body (GCV-5, #11711).
 */
export interface GroundReactionResponse {
  run_id?: string | null;
  engine?: string | null;
  /** False when no ground contact exists */
  available: boolean;
  /** Why the series is unavailable */
  reason?: string | null;
  time_s?: number[];
  feet?: string[];
  events?: Record<string, number>;
  units?: Record<string, string>;
  labels?: Record<string, string>;
  /** Each foot's share of the summed vertical force; null below 10 N */
  load_share?: Record<string, (number | null)[]>;
  /** Per-trace x/y/z/magnitude lists; null marks unavailable samples */
  traces?: Record<string, Record<string, (number | null)[]>>;
  /** Set when a plate trial is overlaid; false means the measurement has no device qualification */
  measured_qualified?: boolean | null;
  /** Which components the overlaid plates observe */
  observability?: Record<string, boolean> | null;
  /** Set when a plate trial is overlaid: where the declared plate uncertainty behind the measured_<foot>_force_sigma_n band came from */
  measured_uncertainty_source?: string | null;
}

/**
 * A titled section of the tool page.
 */
export interface GroupHint {
  id: string;
  title: string;
}

export interface GroupSummaryV1 {
  dimension: "player" | "session" | "club";
  group_value: string;
  estimate: EstimateSummaryV1;
  trust_level: "explicit_user_attested" | "pseudonymous_stable" | "verified_external";
  evidence: string;
}

export interface GroupingDimensionV1 {
  dimension: "player" | "session" | "club";
  column: string;
  trust_level: "explicit_user_attested" | "pseudonymous_stable" | "verified_external";
  evidence: string;
}

export interface HTTPValidationError {
  detail?: ValidationError[];
}

export interface IdentityRequest {
  id: string;
  name: string;
}

/**
 * One launch-monitor row; ``value`` is null when unavailable (GCV-17).
 */
export interface ImpactParameterRow {
  key: string;
  label: string;
  unit: string;
  value?: number | null;
  /** Why the value is unavailable */
  reason?: string | null;
  note?: string | null;
}

/**
 * Target-relative impact parameters card for a run (GCV-17, #11723).
 */
export interface ImpactParametersResponse {
  run_id?: string | null;
  engine?: string | null;
  /** False when no card can be computed */
  available: boolean;
  /** Why the card is unavailable */
  reason?: string | null;
  units: string;
  impact_time_s?: number | null;
  impact_time_source?: string | null;
  frame?: Record<string, unknown>;
  rows?: ImpactParameterRow[];
  d_plane?: Record<string, number | null>;
}

export interface ImpactRunRequest {
  geometry: Record<string, unknown>;
  selection: Record<string, unknown>;
  budget_wall_s: number;
}

/**
 * One ``swing_sim.ball_flight_trajectory/1`` record to import for overlay. ``record`` is accepted as an opaque JSON object rather than a typed model on purpose: the wire's own shape is validated by the vendored Tools reader (fail-closed), not re-declared here. Passing it through unmodified means every field the reader checks — unknown fields, missing fields, malformed provenance, non-monotone samples — is enforced exactly as the wire defines it, from either flight-model family (issue #9352, ADR-0047).
 */
export interface ImportBallFlightTrajectoryRequest {
  /** A ball_flight_trajectory/1 JSON record produced by either flight-model family (ud.flight_models or swing_sim.flight). */
  record: Record<string, unknown>;
}

/**
 * Response after importing a dataset.
 */
export interface ImportResponse {
  dataset_id?: string | null;
  name: string;
  format: string;
  columns: string[];
  row_count: number;
}

/**
 * Request model for importing a single trial from an OpenCap session.
 */
export interface ImportTrialRequest {
  /** Path to the OpenCap session directory */
  session_dir: string;
  /** Trial name to load (defaults to first motion trial) */
  trial?: string | null;
}

/**
 * Response model for trial import.
 */
export interface ImportTrialResponse {
  session_dir: string;
  trial: string;
  trials: string[];
  subject: SubjectResponse;
  model_file?: string | null;
  has_kinematics: boolean;
  kinematics_columns: string[];
  notes: string[];
}

/**
 * An accepted import, in the same shape the page already plots. ``model_name`` and ``trajectory``/``summary`` mirror :class:`BallFlightModelResult` so the page can render an imported curve through the same 3D scene, profile charts, and metrics table as a computed one. ``model_family`` and ``parameter_digest`` carry the provenance the wire mandates; the page always labels an imported curve with both ``model_family`` and ``model_name`` (ADR-0047), never ``model_name`` alone, so it is never confused with a computed curve from the UD registry.
 */
export interface ImportedBallFlightResponse {
  model_name: string;
  model_key: string;
  model_family: string;
  parameter_digest: string;
  source_id: string;
  frame_id: string;
  trajectory: ImportedTrajectorySample[];
  summary: BallFlightSummary;
}

/**
 * Single imported trajectory sample, already in the plot frame.
 */
export interface ImportedTrajectorySample {
  time_s: number;
  position_m: number[];
  velocity_mps?: number[] | null;
}

/**
 * Request model for inspecting an OpenCap session.
 */
export interface InspectSessionRequest {
  /** Path to the OpenCap session directory */
  session_dir: string;
}

/**
 * Response model for session inspection.
 */
export interface InspectSessionResponse {
  session_dir: string;
  trials: string[];
  subject: SubjectResponse;
  model_file?: string | null;
  kinematics_trials: string[];
  notes: string[];
}

/**
 * Body for ``POST /capabilities/{name}/install``.
 */
export interface InstallRequest {
  /** Pass --user to pip. Default false: install into the active venv. */
  allow_user_site: boolean;
  /** Return the command we would run without executing it. */
  dry_run: boolean;
  timeout_seconds: number;
}

/**
 * Body for the install endpoint's response.
 */
export interface InstallResponse {
  install: Record<string, unknown>;
  post_install_report?: FeatureReportModel | null;
}

export interface InterpolationV1 {
  lower_distance_yards: number;
  upper_distance_yards: number;
  fraction: number;
}

/**
 * Response model for joint angle display. See issue #1179
 */
export interface JointAngleDisplay {
  /** Joint name */
  joint_name: string;
  /** Joint angle in radians */
  angle_rad: number;
  /** Joint angle in degrees */
  angle_deg: number;
  /** Joint velocity (rad/s) */
  velocity: number;
  /** Applied torque (N*m) */
  torque: number;
}

/**
 * Single joint position and metadata.
 */
export interface JointData {
  name: string;
  /** [x, y, z] position */
  position: number[];
  confidence: number;
  parent?: string | null;
}

/**
 * Response model for a single joint's info.
 */
export interface JointInfoResponse {
  /** Joint index in state vector */
  index: number;
  /** Joint name */
  name: string;
  /** Maximum absolute torque (N*m) */
  torque_limit: number;
  /** Lower position limit (rad) */
  position_limit_lower: number;
  /** Upper position limit (rad) */
  position_limit_upper: number;
  /** Max absolute velocity (rad/s) */
  velocity_limit: number;
  /** Currently applied torque */
  current_torque: number;
}

export type JsonValue = unknown;

/**
 * One rigid parent-to-child segment of the golfer or club.
 */
export interface KeypointIkBone {
  parent_joint: string;
  child_joint: string;
  length_m: number;
}

/**
 * Permissive body-plus-club keypoints for the WP-2 IK seed (#16390). Carries detector keypoints only; raw video is never accepted here.
 */
export interface KeypointIkRequest {
  /** (frames, joints, 3) z-up metres or (frames, joints, 2) pixels; null marks an unobserved coordinate */
  keypoints: (((number | null)[])[])[];
  /** (frames, joints) in [0, 1] */
  confidence: number[][];
  joint_names: string[];
  bones: KeypointIkBone[];
  /** Detector identity, provenance-screened */
  source_model_id: string;
  /** (3, 3); required for 2-D input */
  camera_intrinsics_px?: number[][] | null;
  /** (3, 4) world-to-camera [R|t]; required for 2-D input */
  camera_extrinsics?: number[][] | null;
  min_confidence: number;
}

/**
 * A WP-2 IK seed pose: ``model_scenario``, never a measurement (ADR 0041).
 */
export interface KeypointIkResponse {
  pipeline: string;
  scope: string;
  provenance_tag: string;
  authoritative: boolean;
  /** Joint order of the response arrays */
  joint_names: string[];
  qpos: number[][];
  fk_positions_m: number[][][];
  active_mask: boolean[][];
  max_bone_drift_m: number;
  weighted_rms_residual: number;
  /** m for 3-D input, px for 2-D input */
  residual_units: string;
  receipt_sha256: string;
}

/**
 * Complete OpenAPI-compatible v2 result envelope.
 */
export interface LaunchMonitorAnalysisResultV2 {
  contract_version: "2.0.0";
  status: "available" | "partial" | "unavailable";
  analysis: Record<string, unknown> | null;
  units: Record<string, MetricUnitsV2>;
  lineage: AnalysisLineageV2;
  missingness: MissingnessV2;
  availability: AvailabilityV2[];
  uncertainty: UncertaintyV2;
  player_identity: PlayerIdentityV2;
  session_identity?: SessionIdentityV2;
  order_evidence?: OrderEvidenceV2;
  vendor_provenance: VendorProvenanceV2[];
  model_provenance: ModelProvenanceV2[];
  claims?: ClaimsV2;
  warnings: string[];
}

/**
 * Launcher manifest as serialized by ``LauncherManifest.to_dict``. ``launcher_csrf_token``/``launcher_csrf_header`` are only present when the manifest is served by the local launcher backend (``local_server.py``), which attaches the local capability token for mutating endpoints.
 */
export interface LauncherManifestResponse {
  /** Manifest schema version */
  version: string;
  /** Manifest description */
  description: string;
  /** Visible tiles */
  tiles: LauncherTileResponse[];
  /** Canonical category -> display label */
  category_labels?: Record<string, string>;
  /** Local launcher capability token (local mode only) */
  launcher_csrf_token?: string | null;
  /** Header name carrying the capability token */
  launcher_csrf_header?: string | null;
}

/**
 * A single launcher tile as serialized by ``LauncherTile.to_dict``.
 */
export interface LauncherTileResponse {
  /** Unique tile identifier */
  id: string;
  /** Display name shown in both launchers */
  name: string;
  /** Brief description under the tile */
  description: string;
  /** Canonical launcher category */
  category: "physics_engine" | "biomechanics" | "simulation" | "motion_matching" | "motion_capture" | "analysis" | "documentation" | "external" | "developer_tools" | "tool";
  /** Engine/handler type for launch dispatch */
  type: string;
  /** Relative path to the script/entry point */
  path: string;
  /** Logo filename relative to assets dir */
  logo: string;
  /** Status chip text (gui_ready, etc.) */
  status: string;
  /** Capability tags */
  capabilities: string[];
  /** Display order (1 = first) */
  order: number;
  /** Engine type for engines */
  engine_type?: string | null;
  /** Provider id for external tiles */
  provider?: string | null;
  /** Provider source root path */
  source_root?: string | null;
  /** Working directory override */
  working_dir?: string | null;
  /** Extra PYTHONPATH roots */
  python_paths?: string[] | null;
  /** URL path for web tools */
  web_route?: string | null;
  /** Web reachability contract (issue #7461) */
  web?: WebLaunchContractResponse | null;
  /** tab | dock | window | external */
  default_launch: string;
  /** Shell surfaces the tile supports (pyqt6, react) */
  shell_surfaces?: string[] | null;
  /** Free-form filter tags */
  tags?: string[] | null;
  /** Hidden legacy-alias tile */
  hidden?: boolean | null;
  /** Why the tile is hidden */
  hidden_reason?: string | null;
  /** Owner of the hidden state */
  hidden_owner?: string | null;
}

/**
 * Login request model.
 */
export interface LoginRequest {
  email: string;
  password: string;
}

/**
 * Login response model.
 */
export interface LoginResponse {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in: number;
  user: UserResponse;
}

export interface LongitudinalClaimsV1 {
  association_scope: "descriptive_directional";
  primary_unit: "player_session_stratum";
  shot_level_inference: boolean;
  causal_improvement: boolean;
  confounder_control_is_causal: boolean;
}

export interface LongitudinalDesignV1 {
  primary_unit: "player_session_stratum";
  session_aggregate: "mean" | "median";
  strata: string[];
  confounders: string[];
  pooled_terms: string[];
}

export interface LongitudinalDimensionV1 {
  order_column: string;
  order_unit: string;
  group_column?: string | null;
  group_dimension?: "player" | "session" | "club" | null;
  trust_level: "explicit_user_attested" | "pseudonymous_stable" | "verified_external";
  evidence: string;
  min_samples: number;
  method: "session-cell-sg-trend/1" | "shot-level-sg-trend/1";
}

export interface LongitudinalMissingnessV1 {
  input_row_count: number;
  included_shot_count: number;
  session_cell_count: number;
  excluded_by_reason: Record<string, number>;
}

export interface LongitudinalPlayerAssociationV1 {
  player_id: string;
  session_count: number;
  estimate_per_order_unit?: number | null;
  direction: "increasing" | "decreasing" | "flat" | "unavailable";
  state: "available" | "unavailable";
  reason_code?: string | null;
  standard_error?: number | null;
  ci_lower?: number | null;
  ci_upper?: number | null;
  p_value?: number | null;
  r_squared?: number | null;
  first_to_last_change?: number | null;
}

/**
 * Bounded rows plus attested identity, order, and session-unit design.
 */
export interface LongitudinalSessionPayloadV1 {
  records: Record<string, unknown>[];
  request: LongitudinalSessionRequestV1;
  context: AnalysisContextV2;
}

/**
 * Scientific choices for session-unit directional association.
 */
export interface LongitudinalSessionRequestV1 {
  metric: string;
  direction: "higher_is_better" | "lower_is_better" | "descriptive_only";
  session_aggregate: "mean" | "median";
  strata: string[];
  confounders: string[];
  minimum_sessions_per_player: number;
  minimum_player_clusters: number;
  confidence_level: number;
  pooled_method: "ud-cluster-robust-fe/1" | "dl-random-effects/1";
}

/**
 * Evidence-bearing result that never labels association as improvement.
 */
export interface LongitudinalSessionResultV1 {
  contract_version: "launch-monitor-longitudinal-session/1.0.0";
  status: "available" | "partial" | "unavailable";
  request: LongitudinalSessionRequestV1;
  design: LongitudinalDesignV1;
  session_aggregates: SessionAggregateV1[];
  player_associations: LongitudinalPlayerAssociationV1[];
  pooled_association: PooledAssociationV1 | null;
  availability: AvailabilityV2[];
  missingness: LongitudinalMissingnessV1;
  lineage: AnalysisLineageV2;
  player_identity: PlayerIdentityV2;
  session_identity: SessionIdentityV2;
  order_evidence: OrderEvidenceV2;
  claims?: LongitudinalClaimsV1;
  warnings: string[];
}

export interface LongitudinalSummaryV1 {
  group_dimension: "player" | "session" | "club" | "all";
  group_value: string;
  method: "session-cell-sg-trend/1" | "shot-level-sg-trend/1";
  sample_count: number;
  slope: number;
  intercept: number;
  r_squared: number;
  p_value: number;
  slope_unit: string;
  trust_level: "explicit_user_attested" | "pseudonymous_stable" | "verified_external";
  evidence: string;
}

/**
 * One job; ``result`` only when ``completed``, ``partial`` only before.
 */
export interface LoopNullspaceJobStatusV1 {
  job_id: string;
  status: "pending" | "running" | "completed" | "failed" | "cancelled";
  stage?: string | null;
  progress_percent: number;
  cache_key: string;
  cache_hit: boolean;
  worker_active: boolean;
  error?: string | null;
  partial?: Record<string, unknown> | null;
  result?: Record<string, unknown> | null;
}

/**
 * What to compute (mirrors :class:`AnalysisOptions`).
 */
export interface LoopNullspaceOptions {
  metric: string;
  include_envelopes: boolean;
  include_allocation: boolean;
  effort_weight: number;
  rate_weight: number;
  sensitivity?: SensitivityOptions | null;
}

/**
 * A job request: a registered source, its frames, the preset and options.
 */
export interface LoopNullspaceRequest {
  source_id: string;
  engine: string;
  preset: string;
  frame_indices: number[];
  options?: LoopNullspaceOptions;
}

/**
 * Request model for distance measurement between bodies. See issue #1179
 */
export interface MeasurementRequest {
  /** First body name */
  body_a: string;
  /** Second body name */
  body_b: string;
}

/**
 * Response model for measurement between bodies. See issue #1179
 */
export interface MeasurementResult {
  /** First body name */
  body_a: string;
  /** Second body name */
  body_b: string;
  /** Euclidean distance (m) */
  distance: number;
  /** Position of body A [x, y, z] */
  position_a: number[];
  /** Position of body B [x, y, z] */
  position_b: number[];
  /** Position difference [dx, dy, dz] */
  delta: number[];
}

/**
 * Response model for measurement tools data. See issue #1179
 */
export interface MeasurementToolsResponse {
  /** All joint angle displays */
  joint_angles: JointAngleDisplay[];
  /** Distance measurements */
  measurements?: MeasurementResult[];
}

/**
 * Fixed/random Fisher-z synthesis with heterogeneity diagnostics.
 */
export interface MetaAnalysisSummaryV1 {
  state: "available" | "unavailable";
  reason_code?: "insufficient_eligible_players" | null;
  contributor_count: number;
  total_sample_count: number;
  fixed_effect_r?: number | null;
  fixed_ci_lower?: number | null;
  fixed_ci_upper?: number | null;
  random_effect_r?: number | null;
  random_ci_lower?: number | null;
  random_ci_upper?: number | null;
  tau_squared?: number | null;
  q_statistic?: number | null;
  i_squared_pct?: number | null;
}

export interface MetricUnitsV2 {
  canonical_unit: string;
  display_unit: string;
  authority: "canonical_registry" | "source_declared" | "unknown";
}

export interface MissingnessV2 {
  input_row_count: number;
  complete_row_count: number;
  missing_by_variable: Record<string, number>;
  non_numeric_by_variable: Record<string, number>;
  excluded_by_reason: Record<string, number>;
  policy: "pairwise" | "listwise" | "fail";
}

/**
 * Request model for Frankenstein mode: comparing two models side by side. See issue #1200
 */
export interface ModelCompareRequest {
  /** Path to first model file */
  model_a_path: string;
  /** Path to second model file */
  model_b_path: string;
}

/**
 * Response model for model comparison (Frankenstein mode). See issue #1200
 */
export interface ModelCompareResponse {
  /** First model data */
  model_a: ModelExplorerResponse;
  /** Second model data */
  model_b: ModelExplorerResponse;
  /** Joint names present in both models */
  shared_joints?: string[];
  /** Joints only in model A */
  unique_to_a?: string[];
  /** Joints only in model B */
  unique_to_b?: string[];
}

/**
 * Request model for model explorer operations. See issue #1200
 */
export interface ModelExplorerRequest {
  /** Path to the model file */
  model_path: string;
  /** Joint name to angle (rad) mapping for FK preview */
  joint_values?: Record<string, number> | null;
}

/**
 * Response model for the model explorer view. See issue #1200
 */
export interface ModelExplorerResponse {
  /** Model name */
  model_name: string;
  /** Flat list of tree nodes */
  tree: URDFTreeNode[];
  /** Number of joints */
  joint_count: number;
  /** Number of links */
  link_count: number;
  /** Model format (urdf/mjcf) */
  model_format: string;
  /** Path to the model file */
  file_path: string;
}

/**
 * Response model for listing available models. See issue #1201
 */
export interface ModelListResponse {
  /** List of available models with name and format */
  models: Record<string, string>[];
}

/**
 * Bounded inline records and the PyQt Models tab's widget-derived inputs. Mirrors ``_ModelParams`` from ``src/tools/launch_monitor_analytics/gui.py`` (``_read_model_params``): ``model`` offers the same five choices, ``random_seed`` keeps the same default and ``[0, 2_147_483_647]`` range as the "Random Seed" spinbox, and ``group_column`` is ``None`` when the "Grouped Holdout" combo reads "(random split)" (``_build_models_tab``), so the API and desktop paths accept identical inputs for :func:`fit_predictive_model`.
 */
export interface ModelPayloadV2 {
  records: Record<string, unknown>[];
  target: string;
  features: string[];
  model: "linear" | "ridge" | "lasso" | "elastic_net" | "mlp";
  random_seed: number;
  group_column?: "monitor_vendor" | "session_id" | "club" | null;
}

export interface ModelProvenanceV2 {
  model_id: string;
  version: string;
  code_commit?: string | null;
  configuration_sha256?: string | null;
  relationship_to_vendor: "independent_physics" | "vendor_comparable_surrogate" | "vendor_reported_output" | "unknown";
}

export interface ModelRequest {
  id: string;
  source_path: string;
  engine: "mujoco" | "drake" | "pinocchio" | "opensim" | "simscape";
  dofs: string[];
}

/**
 * Bounded inline records and the PyQt Relationships tab's PCA/VIF inputs. Mirrors ``_compute_multivariate`` from ``src/tools/launch_monitor_analytics/gui.py``: the same ``metrics`` selection feeds both :func:`compute_pca` and :func:`compute_vif`, so the API and desktop paths accept identical inputs.
 */
export interface MultivariatePayloadV2 {
  records: Record<string, unknown>[];
  metrics: string[];
}

/**
 * Request body for launching a native viewer backend on a run's NPZ.
 */
export interface NativeViewerLaunchRequest {
  backend: string;
  speed: number;
}

/**
 * Toast notification preferences.
 */
export interface NotificationSettings {
  /** Auto-dismiss delay for toasts in milliseconds (500–60000). */
  toast_duration_ms: number;
  /** 'all' shows every toast, 'errors' only errors/warnings, 'silent' suppresses all toasts. */
  verbosity: "all" | "errors" | "silent";
}

/**
 * Evidence defining chronological or ordinal order for longitudinal work.
 */
export interface OrderEvidenceV2 {
  trust_level: "not_provided" | "explicit_user_attested" | "source_reported" | "verified_external" | "untrusted_inferred";
  order_column?: string | null;
  order_kind?: "timestamp" | "ordinal" | "source_sequence" | null;
  unit?: string | null;
  evidence?: string | null;
}

export interface OutcomeProxyClaimsV1 {
  is_strokes_gained: false;
  source_backed: false;
  causal_inference: false;
}

/**
 * Bounded records and explicitly non-SG outcome-proxy request.
 */
export interface OutcomeProxyPayloadV1 {
  records: Record<string, unknown>[];
  request: OutcomeProxyRequestV1;
}

export interface OutcomeProxyRequestV1 {
  carry_column: string;
  lateral_column: string;
  carry_unit: "yd" | "m";
  lateral_unit: "yd" | "m";
  target_distance_yards: number;
  shot_id_column?: string | null;
  confidence_level: number;
  min_samples: number;
}

export interface OutcomeProxyResultV1 {
  contract_version: "launch-monitor-outcome-proxy/1.0.0";
  status: "available" | "partial" | "unavailable";
  metric_name: "expected_proximity_dispersion_proxy";
  unit: "yd";
  value_summary: EstimateSummaryV1;
  row_results: OutcomeProxyRowV1[];
  exclusions: ExclusionSummaryV1;
  formula: string;
  units: Record<string, string>;
  claims?: OutcomeProxyClaimsV1;
  limitations: string[];
}

export interface OutcomeProxyRowV1 {
  source_index: number;
  shot_id?: string | null;
  carry_yards: number;
  lateral_yards: number;
  target_distance_yards: number;
  radial_error_yards: number;
}

/**
 * Where one run of a ball mode starts, for playback jumps (#14473).
 */
export interface PhaseMarkResponse {
  mode: "airborne" | "slide" | "roll" | "rest";
  t_s: number;
  /** Index of the run's first sample */
  index: number;
}

/**
 * Response model for motion pipeline API. Wraps MotionMatchingResult with additional metadata.
 */
export interface PipelineResponse {
  /** Associated request identifier */
  request_id: string;
  /** Whether processing succeeded */
  success: boolean;
  /** Matched trajectory and metrics (if success) */
  result?: Record<string, unknown> | null;
  /** Error message (if failed) */
  error?: string | null;
  /** Per-stage audit log for provenance */
  audit_log?: Record<string, unknown>[];
  /** Additional metadata */
  metadata?: Record<string, unknown>;
}

/**
 * Mapping ``model_time = trial_time + offset_s`` with its provenance.
 */
export interface PlateAlignmentModel {
  offset_s: number;
  sigma_offset_s: number;
  kind: "absolute_utc" | "shot_impact" | "manual" | "cross_correlation";
  note: string;
  derived_from_model?: string | null;
}

/**
 * Declared plate facts (see ``PlateDeclarations``).
 */
export interface PlateDeclarationsModel {
  force_floor_n: number;
  force_fraction: number;
  cop_m: number;
  sensing_depth_sigma_m: number;
  uncertainty_source: string;
  sensing_depth_m: number;
  capacity_n: number;
  device?: string | null;
}

/**
 * Overlay one plate trial on a run's ground reaction.
 */
export interface PlateOverlayRequest {
  /** Run id; defaults to the active run */
  run_id?: string | null;
  /** Impact event marker (s) */
  impact_time_s?: number | null;
  /** Swing '<id>.json' relative to the plate-trial root */
  trial: string;
  handedness: "RH" | "LH";
  /** Stance origin in the world (m) */
  origin_m: number[];
  /** Horizontal unit vector toward the target (default ADR-0041 -Y) */
  target_dir?: number[];
  declared: PlateDeclarationsModel;
  alignment: PlateAlignmentModel;
  reading: PlateReadingModel;
  /** Band factor for the interpolation bias */
  coverage: number;
}

/**
 * Declared channel timing (see ``DeclaredReading``).
 */
export interface PlateReadingModel {
  /** Timing skew within a sample (s) */
  skew_s: number;
  /** How the two CoP channels' skews relate */
  cop_skew: "unknown" | "independent" | "common";
}

/**
 * Request for recording playback control.
 */
export interface PlaybackRequest {
  recording_name: string;
  /** play, pause, stop, seek */
  action: string;
  /** Frame to seek to */
  seek_frame?: number | null;
}

/**
 * Response with current playback state.
 */
export interface PlaybackResponse {
  recording_name: string;
  status: string;
  current_frame: number;
  total_frames: number;
}

/**
 * A player-level estimate and normalized meta-analysis weights.
 */
export interface PlayerAssociationV1 {
  player_id: string;
  estimate: AssociationEstimateV1;
  fixed_weight?: number | null;
  random_weight?: number | null;
}

/**
 * Bounded records, selected pair, and explicit evidence context.
 */
export interface PlayerCovariationPayloadV1 {
  records: Record<string, unknown>[];
  request: PlayerCovariationRequestV1;
  context?: AnalysisContextV2;
}

/**
 * Select one variable pair and the player-level inference rules.
 */
export interface PlayerCovariationRequestV1 {
  x_column: string;
  y_column: string;
  player_column: string;
  min_samples: number;
  confidence_level: number;
}

/**
 * Evidence-bearing result for one selected variable pair.
 */
export interface PlayerCovariationResultV1 {
  contract_version: "launch-monitor-player-covariation/1.0.0";
  analysis_kind: "selected_pair";
  status: "available" | "partial" | "unavailable";
  request: PlayerCovariationRequestV1;
  pooled: AssociationEstimateV1;
  within_player: AssociationEstimateV1;
  between_player: AssociationEstimateV1;
  per_player: PlayerAssociationV1[];
  meta_analysis: MetaAnalysisSummaryV1;
  missingness: CovariationMissingnessV1;
  units: Record<string, MetricUnitsV2>;
  lineage: AnalysisLineageV2;
  availability: AvailabilityV2[];
  uncertainty: CovariationUncertaintyV1;
  player_identity: PlayerIdentityV2;
  vendor_provenance: VendorProvenanceV2[];
  claims?: ClaimsV2;
  definitions: Record<string, string>;
  warnings: string[];
  method_description: string;
}

/**
 * Bounded records and a bounded exploratory pair-scan request.
 */
export interface PlayerCovariationScanPayloadV1 {
  records: Record<string, unknown>[];
  request: PlayerCovariationScanRequestV1;
  context?: AnalysisContextV2;
}

/**
 * Select a bounded exploratory all-pairs scan.
 */
export interface PlayerCovariationScanRequestV1 {
  player_column: string;
  numeric_columns: string[];
  min_samples: number;
  confidence_level: number;
}

/**
 * Evidence-bearing deterministic exploratory pair ranking.
 */
export interface PlayerCovariationScanResultV1 {
  contract_version: "launch-monitor-player-covariation/1.0.0";
  analysis_kind: "pair_scan";
  status: "available" | "partial" | "unavailable";
  request: PlayerCovariationScanRequestV1;
  pair_count: number;
  available_pair_count: number;
  unavailable_pair_count: number;
  ranking: CovariationPairRankV1[];
  lineage: AnalysisLineageV2;
  player_identity: PlayerIdentityV2;
  vendor_provenance: VendorProvenanceV2[];
  claims?: ClaimsV2;
  warnings: string[];
  method_description: string;
}

/**
 * Declared identity evidence; identity is never inferred from layout.
 */
export interface PlayerIdentityV2 {
  trust_level: "not_provided" | "explicit_user_attested" | "pseudonymous_stable" | "verified_external" | "untrusted_inferred";
  /** Explicit player identifier column; session, club, source, file, and row-position fields are forbidden. */
  identifier_column?: string | null;
  evidence?: string | null;
}

/**
 * One enumerable plot type served by the analysis API.
 */
export interface PlotTypeInfo {
  /** Registry id, e.g. 'joint_angles' */
  id: string;
  /** Human-readable dashboard label */
  label: string;
}

/**
 * Catalogue of plot types available from the orchestrator registry.
 */
export interface PlotTypesResponse {
  plot_types: PlotTypeInfo[];
}

/**
 * One pooled estimate, always carrying the name of the estimator. G1-D1: results from different estimators are never numerically compared without the names attached, so ``method`` is required and has no default. ``standard_error``, ``confidence_interval_*`` and ``confidence_level`` are produced by both estimators; ``p_value`` by ``ud-cluster-robust-fe/1``; the heterogeneity block and ``improvement_probability`` by ``dl-random-effects/1``.
 */
export interface PooledAssociationV1 {
  method: "ud-cluster-robust-fe/1" | "dl-random-effects/1";
  estimate_per_order_unit: number;
  standard_error: number;
  confidence_interval_low: number;
  confidence_interval_high: number;
  p_value?: number | null;
  confidence_level: number;
  cluster_count: number;
  session_cell_count: number;
  uncertainty_state: "available";
  tau_squared?: number | null;
  q_statistic?: number | null;
  i_squared_pct?: number | null;
  improvement_probability?: number | null;
}

export interface PrepareShotRequest {
  shot: ShotEnvelopeSchema;
  context_revision: number;
}

export interface PreparedShotResponse {
  prepared_shot_id: string;
  shot_id: string;
  context_revision: number;
  is_armed: boolean;
  created_at_utc: string;
}

/**
 * Available golfer presets.
 */
export interface PresetListResponse {
  presets: GolferPresetInfo[];
}

/**
 * Request body for ``POST /realtime/publish``.
 */
export interface PublishRequest {
  /** Channel name (scope/topic pattern) */
  channel: string;
  payload?: Record<string, unknown>;
}

/**
 * Impact quantities displayed beside the slow-motion collision.
 */
export interface Putt3DCollisionResponse {
  ball_speed_mps: number;
  putter_speed_before_mps: number;
  putter_speed_after_mps: number;
  launch_angle_deg: number;
  spin_rad_s: number;
  impulse_n_s: number;
  contact_time_proxy_s: number;
  kinetic_energy_loss_j: number;
  face_twist_rad_s: number;
  twist_moment_n_m_s: number;
}

/**
 * One frame in the three-dimensional playback trajectory.
 */
export interface Putt3DSampleResponse {
  t_s: number;
  x_m: number;
  y_m: number;
  z_m: number;
  speed_mps: number;
  spin_rad_s: number;
  mode: "airborne" | "slide" | "roll" | "rest";
}

/**
 * Physics and visualization inputs for one three-dimensional putt.
 */
export interface Putt3DSimulationRequest {
  putter_speed_mps: number;
  loft_deg: number;
  head_mass_kg: number;
  head_moi_kg_m2: number;
  coefficient_of_restitution: number;
  hosel_toe_m: number;
  hosel_forward_m: number;
  /** Named core putter head (see /putter-presets); when set it supplies head mass, MOI and hosel offsets, overriding those fields */
  balance_type?: string | null;
  /** Strike offset, toe + / heel - [m] */
  impact_toe_m: number;
  stimp_rating: number;
  grade_percent: number;
  downhill_aspect_deg: number;
  grain_strength: number;
  grain_direction_deg: number;
  rolling_velocity_coefficient: number;
  bump_height_m: number;
  friction_variation: number;
  random_seed: number;
  hole_x_m: number;
  hole_y_m: number;
  /** Strike heading from +x, CCW [deg] */
  aim_heading_deg: number;
  /** Core green shape (#14464); when set it replaces grade_percent, downhill_aspect_deg and bump_height_m */
  green?: GreenShapeRequest | null;
}

/**
 * Complete deterministic playback payload for the R3F client.
 */
export interface Putt3DSimulationResponse {
  /** Roll model that produced this playback (ADR-0045 F1) */
  roll_model: string;
  samples: Putt3DSampleResponse[];
  phases?: PhaseMarkResponse[];
  collision: Putt3DCollisionResponse;
  surface: Putt3DSurfaceResponse;
  holed: boolean;
  total_distance_m: number;
  duration_s: number;
  skid_distance_m: number;
}

/**
 * Surface geometry metadata required by the R3F scene.
 */
export interface Putt3DSurfaceResponse {
  width_m: number;
  height_m: number;
  grade_percent: number;
  downhill_aspect_deg: number;
  hole_x_m: number;
  hole_y_m: number;
}

/**
 * Request to simulate a single putt.
 */
export interface PuttSimulationRequest {
  /** Ball X position on green [m] */
  ball_x: number;
  /** Ball Y position on green [m] */
  ball_y: number;
  /** Stroke speed [m/s] */
  speed: number;
  /** Aim direction X component */
  direction_x: number;
  /** Aim direction Y component */
  direction_y: number;
  /** Green speed (Stimpmeter) [ft] */
  stimp_rating: number;
  /** Green width [m] */
  green_width: number;
  /** Green height [m] */
  green_height: number;
  /** Hole X position [m] */
  hole_x: number;
  /** Hole Y position [m] */
  hole_y: number;
  green?: GreenShapeRequest;
  /** Wind speed [m/s] */
  wind_speed: number;
  /** Wind direction X */
  wind_direction_x: number;
  /** Wind direction Y */
  wind_direction_y: number;
}

/**
 * Response containing putt simulation results.
 */
export interface PuttSimulationResponse {
  /** Roll model that produced this result (ADR-0045 F1) */
  roll_model: string;
  positions: number[][];
  velocities: number[][];
  times: number[];
  /** Ball mode at each sample (#14473) */
  modes?: ("airborne" | "slide" | "roll" | "rest")[];
  phases?: PhaseMarkResponse[];
  holed: boolean;
  final_position: number[];
  total_distance: number;
  duration: number;
}

/**
 * Values at impact; null where the data cannot say.
 */
export interface RateOfClosureImpact {
  handle_twist_deg_s: number | null;
  swing_plane_deg_s: number | null;
  closing_deg_s: number | null;
  figure_8_closing_deg_s: number | null;
  shaft_elevation_deg: number | null;
  twist_to_closing_ratio: number | null;
}

/**
 * One swing's handle orientations and clubhead path in a z-up world (#18584).
 */
export interface RateOfClosureRequest {
  times_s: number[];
  /** Handle frame local-to-world matrices (captures) */
  club_rotations?: [[number, number, number], [number, number, number], [number, number, number]][] | null;
  /** Club body-to-world quaternions (model output) */
  club_quat_wxyz?: [number, number, number, number][] | null;
  /** Unit shaft axis, local */
  grip_to_head_local: [number, number, number];
  clubhead_positions_m: [number, number, number][];
  /** Downswing window for the swing plane fit */
  plane_window_s: [number, number];
  impact_time_s: number;
  handedness: "right" | "left";
}

/**
 * Rates in deg/s, positive closing the face; null marks a missing sample.
 */
export interface RateOfClosureResponse {
  definitions: string;
  handle_twist_deg_s: (number | null)[];
  swing_plane_deg_s: (number | null)[];
  closing_deg_s: (number | null)[];
  figure_8_closing_deg_s: (number | null)[];
  twist_release_time_s: number | null;
  plane_rms_m: number;
  at_impact: RateOfClosureImpact;
}

/**
 * Metadata about a motion capture recording.
 */
export interface RecordingInfo {
  name: string;
  source_type: string;
  total_frames: number;
  duration_seconds: number;
  frame_rate: number;
  joint_names: string[];
}

export interface RefitRequest {
  new_fit_id: string;
  frame_indices: number[];
  knot_count: number;
  coordinate_scales: number[];
  max_iterations: number;
  prior_weight: number;
  smoothness_weight: number;
  closure_weight: number;
  unknown_visibility_weight: number;
  budget_wall_s: number;
  config?: Record<string, unknown> | null;
  shaft_evidence?: Record<string, unknown> | null;
  source_scope?: Record<string, unknown> | null;
  operation: "fit" | "author_initialization" | "restrict_initialization";
  initialization_source: "sampled_parent" | "preserved_spline" | "restricted_spline";
}

/**
 * Request body for token refresh endpoint.
 */
export interface RefreshTokenRequest {
  refresh_token: string;
}

/**
 * Response model for token refresh endpoint.
 */
export interface RefreshTokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
}

/**
 * Bounded inline records and the PyQt Relationships tab's widget inputs. Mirrors ``_RelationshipParams`` from ``src/tools/launch_monitor_analytics/gui.py`` (``_read_relationship_params``): ``method`` offers the same three choices, ``edge_threshold`` keeps the same default and ``[0, 1]`` range as the "Network Edge Threshold" spinbox (``_build_relationships_tab``), and controls that are also selected metrics are dropped as the desktop tab drops them, so the API and desktop paths accept identical inputs for :func:`compute_correlations`.
 */
export interface RelationshipsPayloadV2 {
  records: Record<string, unknown>[];
  metrics: string[];
  controls?: string[];
  method: "pearson" | "spearman" | "kendall";
  edge_threshold: number;
}

export interface ReplayActionRequest {
  action: "play" | "pause" | "stop" | "seek" | "rate";
  target_time_s?: number | null;
  playback_rate?: number | null;
}

export interface ReplayStatusResponse {
  playback_state: string;
  current_time_s: number;
  playback_rate: number;
}

/**
 * Bounded inline records for the web Reports tab. Mirrors the inputs ``_refresh_report``/``export_data``/ ``export_manifest`` read from ``src/tools/launch_monitor_analytics/gui.py``, minus the desktop's imported-session state the web app does not have. ``project_name`` defaults to the desktop's ``clear_project`` default.
 */
export interface ReportPayloadV2 {
  records: Record<string, unknown>[];
  project_name: string;
  treatment_audit_log?: Record<string, unknown>[];
}

export interface ResearchAim {
  source_to_target_rotation: number[][];
  revision: number;
}

export interface ResearchPrepareRequest {
  replay_id: string;
  run_id: string;
  shot_id: string;
  session_id: string;
  created_at_utc: string;
  aim_context: ResearchAim;
  context_revision: number;
}

export interface ResolveUncertainRequest {
  operator_evidence: string;
  confirmed: boolean;
}

/**
 * One result the tool produces and the shared viewer that shows it.
 */
export interface ResultHint {
  kind: string;
  media_type: string;
  viewer: "dispersion_chart" | "kinematics_3d" | "report_preview" | "download";
  title: string;
}

/**
 * Request to create or update a custom theme.
 */
export interface SaveCustomThemeRequest {
  /** Custom theme name */
  name: string;
  /** Color key-value pairs */
  colors: Record<string, string>;
  /** Apply theme immediately after saving */
  apply: boolean;
}

/**
 * Request for scatter analysis (multiple putts with variance).
 */
export interface ScatterAnalysisRequest {
  ball_x: number;
  ball_y: number;
  speed: number;
  direction_x: number;
  direction_y: number;
  n_simulations: number;
  speed_variance: number;
  direction_variance_deg: number;
  green_width: number;
  green_height: number;
  stimp_rating: number;
  green?: GreenShapeRequest;
}

/**
 * Response with scatter analysis results.
 */
export interface ScatterAnalysisResponse {
  /** Roll model that produced these results (ADR-0045 F1) */
  roll_model: string;
  final_positions: number[][];
  holed_count: number;
  total_simulations: number;
  average_distance_from_hole: number;
  make_percentage: number;
}

/**
 * World pose series of one calibrated segment (rotations ``(N, 3, 3)``).
 */
export interface SegmentFrames {
  rotation_world: unknown[];
  origin_world: unknown[];
  calibration_id: string;
}

/**
 * The four sensitivity declarations of ``AnalysisOptions`` (NSX-99, #12728). Every field enters the cache key through ``model_dump``, so a changed covariance, gain, bound, mechanism, strategy or outcome priority is a miss.
 */
export interface SensitivityOptions {
  disturbance_spec: DisturbanceModel[];
  mechanisms?: string[];
  strategy_set?: string[] | null;
  outcome_priority?: string[] | null;
}

export interface SessionAggregateV1 {
  player_id: string;
  session_id: string;
  order_value: number;
  order_unit: string;
  stratum: Record<string, string>;
  shot_count: number;
  metric_value: number;
  confounder_values: Record<string, number>;
}

/**
 * Evidence for repeated-observation session boundaries, never a player ID.
 */
export interface SessionIdentityV2 {
  trust_level: "not_provided" | "explicit_user_attested" | "source_reported" | "verified_external" | "untrusted_inferred";
  identifier_column?: string | null;
  evidence?: string | null;
}

export interface SessionStatusResponse {
  session_id: string;
  destination_id: string;
  state: string;
  capabilities: Record<string, unknown>;
}

/**
 * Request to change the active theme.
 */
export interface SetActiveThemeRequest {
  /** Theme name to activate */
  name: string;
}

export interface ShotEnvelopeSchema {
  schema_version: number;
  shot_id: string;
  session_id: string;
  source_kind: string;
  ball_velocity_m_s: number[];
  ball_angular_velocity_rad_s: number[];
  aim_context: AimContextSchema;
  qualification: ShotQualificationSchema;
  created_at_utc: string;
  model_run_id?: string | null;
  trace_digest?: string | null;
  impact_id?: string | null;
  impact_time_s?: number | null;
}

export interface ShotQualificationSchema {
  contact: string;
  numerical: string;
  scientific: string;
  evidence_refs?: string[];
}

/**
 * Default simulation parameters applied at app start. Mirrors the desktop Configuration tab (see issue #7457); the web simulation store hydrates from these once per app start so an in-session change is never clobbered (#7424).
 */
export interface SimulationDefaultsSettings {
  /** Engine name preselected on the simulation page. */
  default_engine?: string;
  /** Default simulation duration in seconds (0–300]. */
  duration: number;
  /** Default integration timestep in seconds (0–1]. */
  timestep: number;
}

/**
 * Structured error outcome for simulation failures (issue #11149, R09).
 */
export interface SimulationErrorInfo {
  /** Stable machine-readable error code */
  code: string;
  /** Safe user-facing error message */
  message: string;
  /** Pipeline stage where failure occurred: preparation, execution, analysis, persistence */
  stage: string;
  /** Run or correlation identifier */
  run_id?: string | null;
  /** Whether the operation can be retried */
  retriable: boolean;
  /** Actionable retry guidance */
  retry_guidance?: string | null;
  /** Safe contextual metadata without leaking internals */
  details?: Record<string, unknown> | null;
}

/**
 * Request model for physics simulation. Preconditions: - engine_type must be a known engine identifier - duration must be in (0, 300] seconds - timestep (if given) must be in [1e-6, 0.1] seconds
 */
export interface SimulationRequest {
  /** Physics engine to use (mujoco, drake, etc.) */
  engine_type: string;
  /** Path to model file */
  model_path?: string | null;
  /** Simulation duration in seconds */
  duration: number;
  /** Simulation timestep */
  timestep?: number | null;
  /** Initial joint positions/velocities */
  initial_state?: Record<string, unknown> | null;
  /** Control sequence */
  control_inputs?: Record<string, unknown>[] | null;
  /** Analysis configuration */
  analysis_config?: Record<string, unknown> | null;
  /** Optional unique identifier for the simulation run */
  run_id?: string | null;
  /** Whether to permit a variable remainder step for non-divisible durations */
  allow_remainder_step: boolean;
}

/**
 * Response model for simulation results. Postconditions: - frames >= 0 - duration >= 0 - data must contain at least 'states' key on success
 */
export interface SimulationResponse {
  /** Whether simulation completed successfully */
  success: boolean;
  /** Actual simulation duration */
  duration: number;
  /** Number of recorded simulation frames, including initial sample at t=0 */
  frames: number;
  /** Simulation data (states, controls, etc.) */
  data: Record<string, unknown>;
  /** Analysis results if requested */
  analysis_results?: Record<string, unknown> | null;
  /** Paths to exported files */
  export_paths?: string[] | null;
  /** Calculation status: completed, failed, cancelled */
  calculation_status: string;
  /** Analysis status: not_requested, completed, partial, failed */
  analysis_status: string;
  /** Persistence status: not_requested, persisted, failed */
  persistence_status: string;
  /** Structured error details if failure occurred */
  error?: SimulationErrorInfo | null;
  /** Run or correlation identifier */
  run_id?: string | null;
  /** Requested simulation duration in seconds */
  requested_duration?: number | null;
  /** Actual integrated simulation horizon in seconds */
  integrated_duration?: number | null;
  /** Number of physics integration steps executed */
  step_count?: number | null;
  /** Number of retained state samples including t=0 */
  retained_samples?: number | null;
}

/**
 * Response model for simulation runtime statistics. See issue #1202
 */
export interface SimulationStatsResponse {
  /** Current simulation time (s) */
  sim_time: number;
  /** Wall clock time elapsed (s) */
  wall_time: number;
  /** Simulation frames per second */
  fps: number;
  /** Sim time / wall time ratio */
  real_time_factor: number;
  /** Current speed multiplier */
  speed_factor: number;
  /** Whether trajectory is being recorded */
  is_recording: boolean;
  /** Total frames simulated */
  frame_count: number;
}

/**
 * One frame of skeleton data.
 */
export interface SkeletonFrame {
  frame_index: number;
  timestamp: number;
  joints: JointData[];
}

/**
 * Content-addressed source and the sessions it backs.
 */
export interface SourceFileReferenceV2 {
  source_id: string;
  file_sha256: string;
  session_ids: string[];
  source_uri?: string | null;
  rights_status: "public_redistributable" | "restricted_internal" | "permission_required" | "unknown";
}

/**
 * Request model for simulation speed control. Preconditions: - speed_factor must be in [0.1, 10.0] See issue #1202
 */
export interface SpeedControlRequest {
  /** Simulation speed multiplier (0.1x to 10x) */
  speed_factor: number;
}

/**
 * Response model for speed control updates. See issue #1202
 */
export interface SpeedControlResponse {
  /** Applied speed multiplier */
  speed_factor: number;
  /** Status message */
  status: string;
}

/**
 * Lifecycle and result information for a spine study background job.
 */
export interface SpineStudyJobStatusV1 {
  job_id: string;
  status: "pending" | "running" | "completed" | "failed" | "cancelled";
  receipt_path?: string | null;
  error?: string | null;
}

export interface StrokesGainedAnalysisResultV1 {
  contract_version: "launch-monitor-strokes-gained-analysis/1.0.0";
  status: "available" | "partial" | "unavailable";
  metric_name: "source_backed_strokes_gained";
  unit: "strokes";
  value_summary: EstimateSummaryV1;
  baseline: BaselineProvenanceV1;
  formula: string;
  units: Record<string, string>;
  availability: AvailabilityV1;
  uncertainty: StrokesGainedUncertaintyV1;
  row_results: StrokesGainedRowV1[];
  excluded_rows: ExcludedRowV1[];
  exclusions: ExclusionSummaryV1;
  group_summaries: GroupSummaryV1[];
  longitudinal_summaries: LongitudinalSummaryV1[];
  analysis_context: AnalysisContextV2;
  dataset_fingerprint_sha256: string;
  claims?: StrokesGainedClaimsV1;
  warnings: string[];
  limitations: string[];
}

export interface StrokesGainedClaimsV1 {
  is_strokes_gained: true;
  source_backed: true;
  device_emulation: false;
  device_certification: false;
  causal_inference: false;
}

/**
 * Bounded records, verified benchmark, and governed SG request.
 */
export interface StrokesGainedPayloadV1 {
  records: Record<string, unknown>[];
  baseline: ExpectedStrokesBaselineV2;
  request: StrokesGainedRequestV1;
  context?: AnalysisContextV2;
}

export interface StrokesGainedRequestV1 {
  start: CourseStateColumnsV1;
  finish: CourseStateColumnsV1;
  shot_id_column?: string | null;
  confidence_level: number;
  min_samples: number;
  summaries: GroupingDimensionV1[];
  longitudinal?: LongitudinalDimensionV1 | null;
}

export interface StrokesGainedRowV1 {
  source_index: number;
  shot_id?: string | null;
  input_record_sha256: string;
  start: CourseStateValueV1;
  finish: CourseStateValueV1;
  expected_start: number;
  expected_finish: number;
  benchmark_standard_error?: number | null;
  strokes_gained: number;
  start_interpolation: InterpolationV1;
  finish_interpolation: InterpolationV1;
  groups?: Record<string, string>;
  longitudinal_order?: number | null;
}

export interface StrokesGainedUncertaintyV1 {
  sampling_method: string;
  confidence_level: number;
  benchmark_method: string;
  benchmark_standard_error_mean?: number | null;
  assumptions: string[];
}

/**
 * Subject anthropometry and model choice.
 */
export interface SubjectResponse {
  mass_kg?: number | null;
  height_m?: number | null;
  sex?: string | null;
  opensim_model?: string | null;
  subject_id?: string | null;
}

export interface SubmissionReceiptResponse {
  shot_id: string;
  session_id: string;
  state: string;
  destination_id: string;
  attempt_id: string;
  timestamp_utc: string;
  detail: string;
}

export interface SubmitShotRequest {
  prepared_shot_id: string;
  arm_token: string;
}

/**
 * Subscription status options.
 */
export type SubscriptionStatus = "active" | "canceled" | "past_due" | "trialing" | "incomplete";

/**
 * Surface material properties.
 */
export interface SurfaceMaterialResponse {
  name: string;
  friction_coefficient: number;
  rolling_resistance: number;
  restitution: number;
  hardness: number;
  grass_height_m: number;
  compressibility: number;
}

/**
 * One swing: the capture manifest, its peak order and its curves.
 */
export interface SwingCaptureReport {
  kind: "swing";
  schema_version: string;
  label: string;
  /** swing-report-manifest-v1 document */
  manifest: Record<string, unknown>;
  sequence_order: SwingSequenceOrder | null;
  curves: SwingCurves | null;
  playback: SwingPlayback | null;
}

/**
 * One swing to validate and complete (#17825).
 */
export interface SwingCaptureReportRequest {
  /** Swing report or swing-report-manifest-v1 document */
  input: Record<string, unknown>;
}

/**
 * One quantity in both swings on the shared Impact clock.
 */
export interface SwingComparisonCurve {
  units: string;
  baseline: (number | null)[];
  comparison: (number | null)[];
  delta: (number | null)[];
  /** Combined error of the delta */
  limit: (number | null)[];
  /** Shade the difference only where this is true */
  exceeds: (boolean | null)[];
}

/**
 * Overlaid curves; each swing keeps its own elapsed milliseconds.
 */
export interface SwingComparisonCurves {
  from_impact_ms: number[];
  baseline_elapsed_ms: number[];
  comparison_elapsed_ms: number[];
  series: Record<string, SwingComparisonCurve>;
}

/**
 * One event in both swings, in milliseconds from Impact.
 */
export interface SwingComparisonEvent {
  name: string;
  baseline_ms: number;
  comparison_ms: number;
  delta_ms: number;
  /** Limits of the difference */
  bounds_ms: number[];
  status: "aligned" | "exceeds_uncertainty" | "within_uncertainty";
}

/**
 * One metric in both swings, or the reason there is no difference.
 */
export interface SwingComparisonMetric {
  name: string;
  units: string;
  event: string | null;
  baseline: number | null;
  comparison: number | null;
  baseline_provenance: string | null;
  comparison_provenance: string | null;
  delta: number | null;
  /** Limits of the difference */
  bounds: number[] | null;
  /** Peak speeds and gains only */
  percent: number | null;
  status: "exceeds_uncertainty" | "within_uncertainty" | "unavailable";
  reason: string | null;
}

/**
 * Peak order of each swing; never given for an averaged reference.
 */
export interface SwingComparisonOrder {
  baseline: SwingSequenceOrder;
  comparison: SwingSequenceOrder;
}

/**
 * Impact-aligned comparison of two reports.
 */
export interface SwingComparisonReport {
  kind: "comparison";
  schema_version: string;
  pairing: "swing_change" | "shot_type" | "averaged_reference";
  sign: "comparison minus baseline";
  baseline: SwingComparisonSide;
  comparison: SwingComparisonSide;
  events: SwingComparisonEvent[];
  metrics: SwingComparisonMetric[];
  sequence_order: SwingComparisonOrder | null;
  curves: SwingComparisonCurves | null;
  notes: string[];
}

/**
 * Two reports to compare; differences are comparison minus baseline.
 */
export interface SwingComparisonRequest {
  /** Swing report, capture manifest or averaged reference */
  baseline: Record<string, unknown>;
  /** Swing report, capture manifest or averaged reference */
  comparison: Record<string, unknown>;
  /** Defaults to swing_change, or to averaged_reference */
  pairing?: "swing_change" | "shot_type" | "averaged_reference" | null;
}

/**
 * Wire payload matching comparison schema 1.0.0.
 */
export interface SwingComparisonResponse {
  schema_version: string;
  objective_keys: string[];
  units: Record<string, string>;
  raw_values: Record<string, Record<string, number>>;
  matrix: number[][];
  torque_saturation: Record<string, number[]>;
  swing_distance: number[][];
  is_degenerate: boolean;
  diagnostics: Record<string, Record<string, unknown>>;
}

/**
 * Which report stands on one side of a comparison.
 */
export interface SwingComparisonSide {
  kind: "swing" | "averaged";
  label: string;
}

/**
 * One quantity on the capture clock; a missing frame is null.
 */
export interface SwingCurve {
  units: string;
  values: (number | null)[];
  /** Largest error of each value, in the same units */
  limits: (number | null)[];
}

/**
 * Every curve of one swing on its elapsed capture clock.
 */
export interface SwingCurves {
  elapsed_ms: number[];
  series: Record<string, SwingCurve>;
}

/**
 * Request model for swing capture import.
 */
export interface SwingImportRequest {
  /** Path to capture file (C3D, CSV, JSON) */
  file_path: string;
  /** Target frame rate for resampling */
  target_frame_rate: number;
  /** Export trajectory for RL training */
  export_for_rl: boolean;
  /** Output path for RL export */
  output_path?: string | null;
}

/**
 * Response model for swing import.
 */
export interface SwingImportResponse {
  status: string;
  n_frames: number;
  n_joints: number;
  duration: number;
  joint_names: string[];
  phases?: Record<string, number> | null;
  rl_export_path?: string | null;
}

/**
 * Request to optimize downswings across competing objectives.
 */
export interface SwingObjectiveCompareRequest {
  /** Optional preset key or name */
  preset_name?: string | null;
  /** Arm mass in kg */
  arm_mass_kg: number;
  /** Equivalent shaft mass in kg */
  shaft_mass_kg?: number | null;
  /** Equivalent head mass in kg */
  clubhead_mass_kg?: number | null;
  /** Arm length in m */
  arm_length_m: number;
  /** Club length in m */
  club_length_m: number;
  /** Top arm angle in rad */
  top_arm_angle_rad: number;
  /** Top wrist cock angle in rad */
  top_wrist_cock_rad: number;
  /** Downswing duration in s */
  duration_s: number;
  /** Max hub torque in N*m */
  hub_torque_nm: number;
  /** Max wrist torque in N*m */
  wrist_torque_nm: number;
  /** Collocation node count */
  node_count: number;
  /** Optional subset of objective keys to compare (minimum 2) */
  objective_keys?: string[] | null;
}

/**
 * Lines to draw, in world metres with Z up; a missing point is null.
 */
export interface SwingPlayback {
  elapsed_ms: number[];
  /** Name to frames to points; ``club`` ends at the clubhead */
  lines: Record<string, ((number[] | null)[])[]>;
}

/**
 * Everything one portfolio page shows.
 */
export interface SwingPortfolioPage {
  kind: "portfolio_page";
  schema_version: string;
  title: string;
  reports: Record<string, unknown>[];
  comparisons: Record<string, unknown>[];
  wrist_labels: Record<string, Record<string, string>>;
}

/**
 * A portfolio with every report embedded; file names are refused (#17826).
 */
export interface SwingPortfolioRequest {
  /** Portfolio document */
  document: Record<string, unknown>;
}

/**
 * Export a Full or Custom selection of a report as the S4 package.
 */
export interface SwingReportExportRequest {
  /** swing-report-v1 document */
  report: Record<string, unknown>;
  /** Full report or Custom */
  mode: "full" | "custom";
  /** Custom selection (ignored for Full) */
  plot_ids?: string[];
}

/**
 * One plot as the dialog shows it (text only, never data).
 */
export interface SwingReportPlotRow {
  plot_id: string;
  title: string;
  kind: string;
  /** False for a withheld plot */
  enabled: boolean;
  /** 'Not Validated' or advertised */
  status_label: string;
  /** Uncertainty text or withheld reason */
  detail: string;
  unavailable_reason?: string | null;
}

/**
 * A ``swing-report-v1`` document to show; validated by the route.
 */
export interface SwingReportViewRequest {
  /** swing-report-v1 document */
  report: Record<string, unknown>;
}

/**
 * Rows of a validated report plus the default Custom selection.
 */
export interface SwingReportViewResponse {
  report_id: string;
  /** Download name of the export */
  package_filename: string;
  rows: SwingReportPlotRow[];
  /** Enabled plots selected by default in Custom mode */
  default_custom_ids: string[];
  /** Eligible local plot ID to portable choice ID */
  plot_choice_keys?: Record<string, string>;
}

export interface SwingRequest {
  id: string;
  name: string;
  player_id: string;
}

/**
 * Peak order in each sequence convention, and whether they agree.
 */
export interface SwingSequenceOrder {
  check: "consistent" | "differs" | "unresolved";
  order: Record<string, string[]>;
}

/**
 * Request for querying terrain properties at a point.
 */
export interface TerrainQueryRequest {
  /** X coordinate in meters */
  x: number;
  /** Y coordinate in meters */
  y: number;
}

/**
 * Response with terrain properties at a point.
 */
export interface TerrainQueryResponse {
  x: number;
  y: number;
  elevation: number;
  slope_angle_deg: number;
  terrain_type: string;
  friction: number;
  restitution: number;
  rolling_resistance: number;
}

/**
 * Full theme definition with name and colors.
 */
export interface ThemeDefinition {
  name: string;
  is_builtin: boolean;
  colors: Record<string, string>;
}

/**
 * Response for listing themes.
 */
export interface ThemeListResponse {
  themes: Record<string, ThemeDefinition>;
}

/**
 * Generic response for theme operations.
 */
export interface ThemeOperationResponse {
  success: boolean;
  message: string;
  theme_name?: string | null;
}

/**
 * Versioned description of one tool: inputs, UI hints and results.
 */
export interface ToolContract {
  schema_version: 1;
  /** Launcher-manifest tile id */
  tool_id: string;
  title: string;
  input_schema: {
  type: "object";
  properties: Record<string, unknown>;
  [key: string]: unknown;
};
  ui_hints: UiHints;
  results: ResultHint[];
}

/**
 * One row of the tool contract list.
 */
export interface ToolContractSummary {
  /** Launcher-manifest tile id */
  tool_id: string;
  title: string;
  schema_version: number;
}

/**
 * Input values to check against a tool's contract.
 */
export interface ToolInputsRequest {
  inputs?: Record<string, JsonValue>;
}

/**
 * One run; ``results`` maps each kind its contract declares to its value.
 */
export interface ToolRunStatus {
  run_id: string;
  tool_id: string;
  status: "pending" | "running" | "completed" | "failed" | "cancelled";
  progress_percent: number;
  input_digest: string;
  error?: string | null;
  results?: Record<string, JsonValue> | null;
}

/**
 * Request model for trajectory recording control. See issue #1202
 */
export interface TrajectoryRecordRequest {
  /** Recording action: start, stop, or export */
  action: string;
  /** Export format for trajectory data */
  export_format: string;
}

/**
 * Response model for trajectory recording state. See issue #1202
 */
export interface TrajectoryRecordResponse {
  /** Whether recording is active */
  recording: boolean;
  /** Frames recorded so far */
  frame_count: number;
  /** Status message */
  status: string;
  /** Path to exported file */
  export_path?: string | null;
}

/**
 * Versioned transformation applied before analysis.
 */
export interface TransformRecordV2 {
  transform_id: string;
  version: string;
  parameters_sha256: string;
}

/**
 * Bounded inline records and the PyQt Data Treatment tab's widget inputs. Mirrors ``_read_treatment_config`` from ``src/tools/launch_monitor_analytics/gui.py``: ``robust_z_threshold`` keeps the same default and ``[1, 20]`` range as the "Modified Z Threshold" spinbox (``_build_treatment_tab``), and ``required_metrics``/ ``outlier_metrics`` behave like the comma-separated text fields — whitespace-only or empty entries are dropped — so the API and desktop paths accept identical inputs for :func:`apply_treatment`.
 */
export interface TreatmentPayloadV2 {
  records: Record<string, unknown>[];
  required_metrics?: string[];
  outlier_metrics?: string[];
  robust_z_threshold: number;
  exclude_flagged: boolean;
  filters?: FilterRulePayload[];
}

/**
 * Bounded inline records and the PyQt Trends tab's widget-derived inputs. Mirrors ``_TrendParams`` from ``src/tools/launch_monitor_analytics/gui.py`` (``_read_trend_params``): ``rolling_window`` keeps the same default and the ``[3, 500]`` range as the Trends tab's spinbox (``_build_trends_tab``), so the API and desktop paths accept identical inputs for :func:`analyze_trend`.
 */
export interface TrendPayloadV2 {
  records: Record<string, unknown>[];
  metric: string;
  time_column: string;
  rolling_window: number;
}

/**
 * Descriptor for a single URDF joint. See issue #1201
 */
export interface URDFJointDescriptor {
  /** Joint name */
  name: string;
  /** Joint type: revolute, prismatic, fixed, continuous, floating */
  joint_type: string;
  /** Parent link name */
  parent_link: string;
  /** Child link name */
  child_link: string;
  /** Joint origin [x, y, z] */
  origin?: number[];
  /** Joint orientation [roll, pitch, yaw] */
  rotation?: number[];
  /** Joint rotation axis [x, y, z] */
  axis?: number[];
  /** Lower position limit (rad) */
  lower_limit?: number | null;
  /** Upper position limit (rad) */
  upper_limit?: number | null;
}

/**
 * Geometry descriptor for a single URDF link visual. See issue #1201
 */
export interface URDFLinkGeometry {
  /** Name of the link */
  link_name: string;
  /** Geometry type: box, cylinder, sphere, or mesh */
  geometry_type: string;
  /** Geometry dimensions (size, radius, length, etc.) */
  dimensions?: Record<string, number>;
  /** Translation [x, y, z] */
  origin?: number[];
  /** Rotation [roll, pitch, yaw] in radians */
  rotation?: number[];
  /** RGBA color [r, g, b, a] */
  color?: number[];
  /** Path to mesh file if type=mesh */
  mesh_path?: string | null;
}

/**
 * Response model for parsed URDF model data. Provides all the information needed to render the model in the frontend Three.js scene without direct XML parsing. See issue #1201
 */
export interface URDFModelResponse {
  /** Name of the robot model */
  model_name: string;
  /** Visual geometries for links */
  links: URDFLinkGeometry[];
  /** Joint descriptors */
  joints: URDFJointDescriptor[];
  /** Root link name (no parent) */
  root_link: string;
  /** Raw URDF XML for advanced clients */
  urdf_raw?: string | null;
}

/**
 * A single node in the URDF tree for the model explorer. See issue #1200
 */
export interface URDFTreeNode {
  /** Unique node ID */
  id: string;
  /** Display name */
  name: string;
  /** Node type: link, joint, or root */
  node_type: string;
  /** Parent node ID */
  parent_id?: string | null;
  /** Child node IDs */
  children?: string[];
  /** Node-specific properties */
  properties?: Record<string, unknown>;
}

/**
 * Groups in page order, and field hints keyed by input property name.
 */
export interface UiHints {
  groups: GroupHint[];
  fields?: Record<string, FieldHint>;
}

export interface UncertaintyV2 {
  confidence_level: number;
  correlation_interval: string;
  regression_interval: string;
  multiplicity_adjustment: string;
  assumptions: string[];
}

/**
 * Usage quota item schema.
 */
export interface UsageQuotaItem {
  used: number;
  limit: number;
  remaining: number;
}

/**
 * Response model for usage info endpoint.
 */
export interface UsageSummaryResponse {
  subscription_tier: string;
  api_calls: UsageQuotaItem;
  video_analyses: UsageQuotaItem;
  simulations: UsageQuotaItem;
}

/**
 * User creation model.
 */
export interface UserCreate {
  email: string;
  full_name?: string | null;
  organization?: string | null;
  /** Password must be at least 8 characters */
  password: string;
}

/**
 * User response model (excludes sensitive data).
 */
export interface UserResponse {
  email: string;
  full_name?: string | null;
  organization?: string | null;
  id: number;
  role: UserRole;
  is_active: boolean;
  is_verified: boolean;
  subscription_status: SubscriptionStatus;
  api_calls_this_month: number;
  video_analyses_this_month: number;
  simulations_this_month: number;
  created_at: string;
  last_login?: string | null;
}

/**
 * User roles for role-based access control.
 */
export type UserRole = "free" | "professional" | "enterprise" | "admin";

/**
 * Valid inputs with defaults filled in, and the digest that names them.
 */
export interface ValidatedToolInputs {
  tool_id: string;
  schema_version: number;
  inputs: Record<string, JsonValue>;
  /** Hex SHA-256 of the inputs */
  input_digest: string;
}

export interface ValidationError {
  loc: (string | number)[];
  msg: string;
  type: string;
  input?: unknown;
  ctx?: Record<string, unknown>;
}

export interface VendorProvenanceV2 {
  vendor: string;
  models: string[];
  software_versions: string[];
  row_count: number;
  metric_statuses: Record<string, string[]>;
}

/**
 * Response model for video analysis results.
 */
export interface VideoAnalysisResponse {
  /** Original filename */
  filename: string;
  /** Total frames in video */
  total_frames: number;
  /** Frames with valid pose detection */
  valid_frames: number;
  /** Average confidence score */
  average_confidence: number;
  /** Quality assessment metrics */
  quality_metrics: Record<string, unknown>;
  /** Pose estimation results */
  pose_data: Record<string, unknown>[];
}

export interface VideoExportRequest {
  shaft_evidence?: Record<string, unknown> | null;
  shape_overlay?: Record<string, unknown> | null;
  caption_overlay?: Record<string, unknown> | null;
  force_layer?: ForceLayerRequest;
}

/**
 * One bounded, chronological batch of video-clock samples in seconds.
 */
export interface VideoGlyphTimes {
  times_s: number[];
}

/**
 * How a tile is reachable from the web app (issue #7461). Mirrors ``src.config.launcher_manifest_loader.WebLaunchContract``.
 */
export interface WebLaunchContractResponse {
  /** route | native-window | unavailable */
  mode: string;
  /** In-app route for mode 'route' */
  route?: string | null;
  /** Why unavailable, for mode 'unavailable' */
  reason?: string | null;
}

/**
 * Full per-user web settings document (GET/PUT /settings).
 */
export interface WebSettings {
  appearance?: AppearanceSettings;
  notifications?: NotificationSettings;
  simulation_defaults?: SimulationDefaultsSettings;
}

/**
 * Categorical origin of an overlay wrench.
 */
export type WrenchKind = "joint_actuator" | "joint_reaction" | "contact" | "grip" | "external" | "gravity" | "muscle";
