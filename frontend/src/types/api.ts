export type SatelliteCategory = 'iss' | 'starlink' | 'debris';

export type DataFreshness = 'fresh' | 'stale' | 'unknown';

export type DataSourceStatus = 'live' | 'persisted' | 'stale' | 'demonstration' | 'unavailable' | string;

export type ReferenceTimeMode = 'realtime' | 'demonstration' | string;

export interface HealthResponse {
  application: string;
  status: string;
  version: string;
}

export interface SatelliteRecord {
  object_name: string;
  norad_cat_id: number;
  object_id: string | null;
  category: SatelliteCategory;
  epoch: string | null;
  inclination: number | null;
  eccentricity: number | null;
  ra_of_asc_node: number | null;
  arg_of_pericenter: number | null;
  mean_anomaly: number | null;
  mean_motion: number | null;
  bstar: number | null;
  retrieved_at: string;
  source_provider: string;
  source_category: string;
  freshness: DataFreshness;
  skyfield_valid: boolean;
  raw_omm: Record<string, unknown>;
}

export interface SatelliteListResponse {
  total: number;
  satellites: SatelliteRecord[];
  last_retrieved_at: string | null;
  cache_status: DataFreshness;
  data_source_status: DataSourceStatus;
  offline_mode: boolean;
  warnings: string[];
}

export interface SatelliteSummaryResponse {
  total_tracked: number;
  iss_count: number;
  starlink_count: number;
  debris_count: number;
  last_retrieved_at: string | null;
  data_source_status: DataSourceStatus;
  offline_mode: boolean;
  warnings: string[];
}

export interface CartesianPosition {
  x_km: number;
  y_km: number;
  z_km: number;
}

export interface CartesianVelocity {
  vx_km_s: number;
  vy_km_s: number;
  vz_km_s: number;
  speed_km_s: number;
}

export interface GeographicPosition {
  latitude_deg: number;
  longitude_deg: number;
  altitude_km: number;
}

export interface PropagationWarning {
  norad_cat_id: number | null;
  object_name: string | null;
  timestamp_utc: string | null;
  reason: string;
}

export interface OrbitalPosition {
  object_name: string;
  norad_cat_id: number;
  category: SatelliteCategory;
  source_category: string;
  calculation_timestamp_utc: string;
  orbital_epoch: string | null;
  retrieved_at: string;
  orbital_element_age_seconds: number | null;
  freshness: DataFreshness;
  position: CartesianPosition;
  velocity: CartesianVelocity;
  geographic: GeographicPosition;
}

export interface OrbitPositionsResponse {
  calculation_timestamp_utc: string;
  coordinate_frame: string;
  geographic_datum: string;
  propagation_model: string;
  total_available: number;
  selected_count: number;
  successful_count: number;
  failed_count: number;
  positions: OrbitalPosition[];
  cache_status: DataFreshness;
  data_source_status: DataSourceStatus;
  offline_mode: boolean;
  reference_time_mode: ReferenceTimeMode;
  warnings: string[];
  propagation_failures: PropagationWarning[];
}

export interface SingleOrbitPositionResponse {
  object_name: string;
  norad_cat_id: number;
  category: SatelliteCategory;
  source_category: string;
  calculation_timestamp_utc: string;
  orbital_epoch: string | null;
  retrieved_at: string;
  orbital_element_age_seconds: number | null;
  freshness: DataFreshness;
  coordinate_frame: string;
  geographic_datum: string;
  propagation_model: string;
  position: CartesianPosition;
  velocity: CartesianVelocity;
  geographic: GeographicPosition;
  data_source_status: DataSourceStatus;
  offline_mode: boolean;
  reference_time_mode: ReferenceTimeMode;
  warnings: string[];
}

export interface TrajectorySample {
  timestamp_utc: string;
  position: CartesianPosition;
  velocity: CartesianVelocity;
  geographic: GeographicPosition;
}

export interface FailedTrajectorySample {
  timestamp_utc: string;
  reason: string;
}

export interface OrbitPredictionResponse {
  object_name: string;
  norad_cat_id: number;
  category: SatelliteCategory;
  source_category: string;
  start_time_utc: string;
  end_time_utc: string;
  duration_hours: number;
  step_seconds: number;
  requested_samples: number;
  successful_samples: number;
  failed_samples: number;
  coordinate_frame: string;
  geographic_datum: string;
  propagation_model: string;
  orbital_epoch: string | null;
  retrieved_at: string;
  orbital_element_age_seconds: number | null;
  freshness: DataFreshness;
  trajectory: TrajectorySample[];
  failed_samples_detail: FailedTrajectorySample[];
  data_source_status: DataSourceStatus;
  offline_mode: boolean;
  reference_time_mode: ReferenceTimeMode;
  warnings: string[];
}

export interface ReadinessResponse {
  status: string;
  version: string;
  total_tracked: number;
  data_source_status: DataSourceStatus;
  offline_mode: boolean;
  session_store_initialized: boolean;
}

export interface AIStatusResponse {
  llm: {
    enabled: boolean;
    config_valid?: boolean;
    config_error?: string | null;
    provider: string;
    model_id?: string;
    model?: string;
    base_url?: string | null;
    api_key_configured?: boolean;
    initialized?: boolean;
    shutting_down?: boolean;
    provider_reachable?: boolean | null;
    model_available?: boolean | null;
    capabilities?: string[];
    active_requests?: number;
    queued_requests?: number;
    max_concurrent?: number;
    max_queued?: number;
    warnings?: string[];
  };
  active_sessions: number;
  estimated_session_memory_bytes: number;
  session_store_initialized: boolean;
}

export interface ConjunctionSelectionContext {
  eventId: string | null;
  primaryNoradId: number | null;
  secondaryNoradId: number | null;
  tcaUtc: string | null;
  datasetId: string | null;
}

export interface ManeuverContextLink {
  resultId: string | null;
  conjunctionEventId: string | null;
  datasetId: string | null;
}

export interface FlightDirectorContext {
  sessionId: string | null;
  contextVersion: number | null;
}

export type ScreeningMode = 'satellites_vs_debris' | 'satellites_vs_satellites' | 'single_vs_all' | 'all_pairs';
export type ScreeningCompleteness = 'complete' | 'partial' | 'failed';
export type RiskLevel = 'LOW' | 'MODERATE' | 'HIGH' | 'CRITICAL';
export type DataConfidenceLevel = 'HIGH' | 'MEDIUM' | 'LOW' | 'INSUFFICIENT';

export interface ConjunctionObjectState {
  object_name: string;
  norad_cat_id: number;
  category: SatelliteCategory;
  orbital_epoch_utc: string | null;
  retrieved_at_utc: string;
  position_gcrs_km: CartesianPosition;
  velocity_gcrs_km_s: CartesianVelocity;
  orbital_element_age_at_tca_seconds: number | null;
  freshness: DataFreshness;
  data_source_status: DataSourceStatus;
}

export interface ConjunctionEvent {
  event_id: string;
  dataset_id: string;
  tca_utc: string;
  minimum_separation_km: number;
  relative_speed_km_s: number;
  relative_position_gcrs_km: CartesianPosition;
  relative_velocity_gcrs_km_s: CartesianVelocity;
  time_until_tca_seconds: number;
  has_passed: boolean;
  refinement_status: string;
  achieved_tolerance_seconds: number | null;
  is_boundary_constrained: boolean;
  object_a: ConjunctionObjectState;
  object_b: ConjunctionObjectState;
  warnings: string[];
}

export interface ScreeningSummary {
  screening_id: string;
  dataset_id: string;
  screening_mode: ScreeningMode;
  start_time_utc: string;
  end_time_utc: string;
  generated_at_utc: string;
  evaluation_reference_time_utc: string;
  horizon_hours: number;
  coarse_step_seconds: number;
  threshold_km: number;
  target_norad_id: number | null;
  category_filter: string | null;
  result_limit: number;
  available_objects: number;
  selected_objects: number;
  filtered_out_objects: number;
  eligible_pairs: number;
  fully_screened_pairs: number;
  partially_screened_pairs: number;
  unprocessed_pairs: number;
  skipped_pairs: number;
  failed_objects: number;
  failed_propagation_samples: number;
  candidate_intervals: number;
  subdivided_intervals: number;
  unresolved_intervals: number;
  unexamined_intervals: number;
  refinement_failures: number;
  total_events_detected: number;
  retained_events: number;
  returned_events: number;
  is_truncated: boolean;
  is_count_incomplete: boolean;
  served_from_cache: boolean;
  computation_time_ms: number;
  coordinate_frame: string;
  propagation_model: string;
  data_source_status: DataSourceStatus;
  freshness: DataFreshness;
  offline_mode: boolean;
  reference_time_mode: ReferenceTimeMode;
  completeness: ScreeningCompleteness;
  warnings: string[];
}

export interface CollisionScreenResponse {
  summary: ScreeningSummary;
  events: ConjunctionEvent[];
}

export interface LatestCollisionSummaryResponse {
  has_completed_screening: boolean;
  is_based_on_older_dataset: boolean;
  message: string;
  summary: ScreeningSummary | null;
}

export type CollisionJobStatus =
  | 'queued'
  | 'running'
  | 'cancelling'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'timed_out'
  | 'expired';

export interface CollisionJobProgress {
  stage: string;
  completed_units: number | null;
  total_units: number | null;
  percent: number | null;
  indeterminate: boolean;
  updated_at_utc: string;
}

export interface CollisionJobError {
  code: string;
  message: string;
  status_code: number;
}

export interface CollisionJobSubmitRequest {
  mode?: ScreeningMode;
  start_time?: string;
  horizon_hours?: number;
  coarse_step_seconds?: number;
  threshold_km?: number;
  target_norad_id?: number;
  category?: string;
  limit?: number;
  idempotency_key?: string;
  session_id?: string;
}

export interface CollisionCapabilitiesResponse {
  sync_max_horizon_hours: number;
  bg_max_horizon_hours: number;
  max_objects: number;
  max_pairs: number;
  max_coarse_pair_intervals: number;
  max_candidate_intervals: number;
  max_refinement_evals: number;
  max_limit: number;
  supported_steps_seconds: number[];
}

export interface CollisionJobStatusResponse {
  job_id: string;
  status: CollisionJobStatus;
  deduplicated: boolean;
  queue_position: number | null;
  progress: CollisionJobProgress;
  elapsed_execution_seconds: number | null;
  queue_wait_seconds: number;
  created_at_utc: string;
  started_at_utc: string | null;
  updated_at_utc: string;
  completed_at_utc: string | null;
  expires_at_utc: string | null;
  dataset_id: string | null;
  resolved_reference_time_utc: string | null;
  summary: ScreeningSummary | null;
  diagnostics: Record<string, unknown> | null;
  error: CollisionJobError | null;
}

export interface RiskComponentContributions {
  separation_score: number;
  urgency_score: number;
  relative_velocity_score: number;
  total_score: number;
  separation_weight: number;
  urgency_weight: number;
  relative_velocity_weight: number;
}

export interface DataConfidenceAssessment {
  confidence_level: DataConfidenceLevel;
  max_orbital_element_age_seconds: number | null;
  worst_freshness: DataFreshness;
  screening_completeness: ScreeningCompleteness | null;
  refinement_status: string;
  achieved_tolerance_seconds: number | null;
  is_boundary_constrained: boolean;
  missing_fields: string[];
  uncertainty_factors: string[];
  confidence_note: string;
}

export interface RecommendedAction {
  action_code: string;
  urgency_tier: string;
  requires_data_verification: boolean;
  requires_additional_validation: boolean;
  summary: string;
}

export interface ConjunctionRiskAssessment {
  event_id: string;
  dataset_id: string;
  object_a_norad_id: number;
  object_a_name: string;
  object_a_category: SatelliteCategory;
  object_b_norad_id: number;
  object_b_name: string;
  object_b_category: SatelliteCategory;
  tca_utc: string;
  assessment_reference_time_utc: string;
  time_until_tca_seconds: number;
  is_past_conjunction: boolean;
  minimum_separation_km: number;
  relative_speed_km_s: number;
  risk_score: number;
  risk_classification: RiskLevel;
  score_contributions: RiskComponentContributions;
  data_confidence: DataConfidenceAssessment;
  primary_factors: string[];
  recommended_priority: string;
  recommended_action: RecommendedAction;
  warnings: string[];
  scientific_limitations: string[];
  algorithm_version: string;
}

export interface BatchRiskAssessmentSummary {
  total_assessed: number;
  counts_by_risk_level: Record<string, number>;
  counts_by_confidence_level: Record<string, number>;
  upcoming_conjunctions_count: number;
  past_conjunctions_count: number;
  highest_upcoming_risk_event_id: string | null;
  highest_upcoming_risk_score: number | null;
  highest_risk_event_id: string | null;
  highest_risk_score: number | null;
  screening_completeness: ScreeningCompleteness | null;
  computation_time_ms: number;
  algorithm_version: string;
}

export interface BatchRiskAssessmentResponse {
  summary: BatchRiskAssessmentSummary;
  assessments: ConjunctionRiskAssessment[];
}

export interface ManeuverDeltaVInput {
  radial_m_s?: number;
  along_track_m_s?: number;
  cross_track_m_s?: number;
  gcrs_x_m_s?: number;
  gcrs_y_m_s?: number;
  gcrs_z_m_s?: number;
}

export interface ManeuverDeltaVSummary {
  input_frame: 'rtn' | 'gcrs';
  radial_m_s: number;
  along_track_m_s: number;
  cross_track_m_s: number;
  gcrs_x_m_s: number;
  gcrs_y_m_s: number;
  gcrs_z_m_s: number;
  gcrs_vx_km_s: number;
  gcrs_vy_km_s: number;
  gcrs_vz_km_s: number;
  magnitude_m_s: number;
  magnitude_km_s: number;
}

export interface ClosestApproachResult {
  tca_utc: string | null;
  tca_elapsed_seconds: number | null;
  minimum_separation_km: number | null;
  relative_speed_km_s: number | null;
  status: string;
  refinement_iterations: number;
  function_evaluations: number;
  warnings: string[];
}

export interface CandidateResult {
  candidate_id: string;
  burn_time_utc: string;
  delta_v: ManeuverDeltaVSummary;
  post_maneuver_closest_approach: ClosestApproachResult;
  nominal_reference_separation_km: number | null;
  separation_improvement_km: number | null;
  separation_improvement_fraction: number | null;
  integration_status: string;
  continuous_domain_status: string;
  suitability_status: string;
  candidate_status: string;
  is_pareto_optimal: boolean;
  not_yet_secondary_screened: boolean;
  function_evaluations: number;
  computation_time_seconds: number;
  warnings: string[];
}

export interface SecondaryEncounterComparison {
  association_id: string;
  secondary_norad_id: number;
  secondary_name: string;
  secondary_category: SatelliteCategory;
  is_original_conjunction_object: boolean;
  nominal_tca_utc: string | null;
  nominal_separation_km: number | null;
  maneuvered_tca_utc: string | null;
  maneuvered_separation_km: number | null;
  separation_change_km: number | null;
  association_status: string;
  crosses_reporting_threshold: boolean;
  violates_secondary_constraint: boolean;
  search_completeness: ScreeningCompleteness;
  warnings: string[];
}

export interface CatalogCoverageSummary {
  objects_considered: number;
  eligible_objects: number;
  excluded_objects: number;
  fully_assessed_objects: number;
  partially_assessed_objects: number;
  unexamined_objects: number;
  broad_phase_time_seconds: number;
  narrow_phase_time_seconds: number;
  reconstruction_time_seconds: number;
}

export interface SecondaryScreeningResult {
  screening_id: string;
  finalist_ref_id: string;
  candidate_id: string;
  target_norad_id: number;
  burn_time_utc: string;
  delta_v: ManeuverDeltaVSummary;
  final_status: string;
  capability_status: string;
  original_encounter_comparison: SecondaryEncounterComparison | null;
  secondary_encounters: SecondaryEncounterComparison[];
  total_secondary_encounters_detected: number;
  newly_introduced_count: number;
  worsened_existing_count: number;
  improved_existing_count: number;
  conflict_count: number;
  max_secondary_risk_score: number | null;
  max_secondary_risk_level: RiskLevel | null;
  coverage: CatalogCoverageSummary;
  completeness: ScreeningCompleteness;
  reason_codes: string[];
  expires_at_utc: string;
  warnings: string[];
  scientific_limitations: string[];
}

export interface ModelDisagreementReport {
  status: string;
  metrics?: {
    max_position_diff_km: number;
    tca_position_diff_km: number | null;
    max_velocity_diff_km_s: number;
  } | null;
  note: string;
  warnings: string[];
}

export interface FinalManeuverAssessmentRequest {
  conjunction_event_id: string;
  target_norad_id: number;
  secondary_norad_id: number;
  burn_window_start_utc: string;
  burn_window_end_utc: string;
  evaluation_horizon_hours: number;
  min_delta_v_m_s: number;
  max_delta_v_m_s: number;
  target_separation_km: number;
  secondary_threshold_km?: number;
  min_secondary_separation_km?: number;
  max_acceptable_risk_level?: RiskLevel;
  max_finalists_to_screen?: number;
  search_profile: 'default' | 'extended';
  max_candidates: number;
  max_wall_clock_seconds: number;
  dynamics_model: 'central_gravity' | 'central_plus_j2';
  evaluation_reference_time_utc?: string | null;
}

export interface FinalManeuverAssessmentResponse {
  result_id: string;
  assessment_id: string;
  conjunction_event_id: string;
  dataset_id: string;
  evaluation_reference_time_utc: string;
  original_catalog_encounter: ConjunctionEvent;
  original_risk_assessment: ConjunctionRiskAssessment;
  optimization_status: string;
  candidates_evaluated: number;
  candidates_suitable: number;
  selected_candidate: CandidateResult | null;
  selected_burn_time_utc: string | null;
  selected_delta_v: ManeuverDeltaVSummary | null;
  original_tca_utc: string;
  maneuvered_tca_utc: string | null;
  representation_consistent_improvement_km: number | null;
  secondary_screening: SecondaryScreeningResult | null;
  newly_introduced_encounters: SecondaryEncounterComparison[];
  worsened_existing_encounters: SecondaryEncounterComparison[];
  evaluated_finalist_outcomes: SecondaryScreeningResult[];
  assessment_completeness: string;
  catalog_coverage: CatalogCoverageSummary | null;
  screening_completeness: ScreeningCompleteness | null;
  candidate_suitability: string | null;
  final_status: string;
  capability_status: string;
  model_disagreement: ModelDisagreementReport | null;
  data_freshness: DataFreshness;
  data_source_status: DataSourceStatus;
  execution_time_seconds: number;
  reason_codes: string[];
  expires_at_utc: string;
  warnings: string[];
  scientific_limitations: string[];
}

export interface TrajectorySamples {
  timestamps_utc: string[];
  positions_gcrs_km: CartesianPosition[];
  velocities_gcrs_km_s: CartesianVelocity[];
}

export interface OrbitalStateVector {
  timestamp_utc: string;
  position_gcrs_km: CartesianPosition;
  velocity_gcrs_km_s: CartesianVelocity;
}

export interface DeviationMetrics {
  max_position_diff_km: number;
  final_position_diff_km: number;
  tca_position_diff_km: number | null;
  max_velocity_diff_km_s: number;
  final_velocity_diff_km_s: number;
  tca_velocity_diff_km_s: number | null;
}

export interface NumericalDiagnosticsReport {
  finite_state_valid: boolean;
  continuous_domain_status: string;
  diagnostics_passed: boolean;
  convergence_verified: boolean;
  baseline_max_rel_energy_drift: number | null;
  baseline_max_rel_angmom_drift: number | null;
  maneuvered_max_rel_energy_drift: number | null;
  maneuvered_max_rel_angmom_drift: number | null;
  zero_dv_equivalence_verified: boolean;
  derivative_consistency_error_km_s: number | null;
  small_maneuver_near_resolution: boolean;
  warnings: string[];
}

export interface ParetoFrontierEntry {
  candidate_id: string;
  delta_v_magnitude_m_s: number;
  post_maneuver_separation_km: number;
}

export interface PublicFinalistSummary {
  finalist_ref_id: string;
  candidate_id: string;
  burn_time_utc: string;
  delta_v: ManeuverDeltaVSummary;
  post_maneuver_separation_km: number | null;
  is_pareto_optimal: boolean;
  expires_at_utc: string;
}

export interface PublicManeuverOptimizeRequest {
  conjunction_event_id: string;
  target_norad_id: number;
  secondary_norad_id: number;
  burn_window_start_utc: string;
  burn_window_end_utc: string;
  evaluation_horizon_hours: number;
  min_delta_v_m_s: number;
  max_delta_v_m_s: number;
  target_separation_km: number;
  lead_time_seconds?: number;
  search_profile: 'default' | 'extended';
  max_candidates: number;
  max_wall_clock_seconds: number;
  dynamics_model: 'central_gravity' | 'central_plus_j2';
  evaluation_reference_time_utc?: string | null;
}

export interface PublicManeuverOptimizeResponse {
  result_id: string;
  optimization_id: string;
  status: string;
  candidates_evaluated: number;
  candidates_suitable: number;
  candidates_pareto_optimal: number;
  pareto_frontier: ParetoFrontierEntry[];
  selected_min_dv: CandidateResult | null;
  selected_max_separation: CandidateResult | null;
  selected_balanced: CandidateResult | null;
  selected_below_target: CandidateResult | null;
  all_candidates: CandidateResult[];
  finalist_references: PublicFinalistSummary[];
  total_computation_time_seconds: number;
  global_budget_exhausted: boolean;
  expires_at_utc: string;
  warnings: string[];
  scientific_limitations: string[];
}

export interface PublicManeuverSimulateRequest {
  conjunction_event_id: string;
  target_norad_id: number;
  maneuver_time_utc: string;
  horizon_hours: number;
  delta_v: ManeuverDeltaVInput;
  dynamics_model: 'central_gravity' | 'central_plus_j2';
  evaluation_reference_time_utc?: string | null;
  output_step_seconds?: number;
}

export interface ManeuverSimulationResult {
  simulation_id: string;
  context_id: string;
  dataset_id: string;
  target_norad_id: number;
  target_object_name: string;
  target_category: SatelliteCategory;
  conjunction_event_id: string | null;
  capability_status: string;
  maneuver_time_utc: string;
  evaluation_reference_time_utc: string;
  simulation_start_utc: string;
  simulation_end_utc: string;
  actual_completed_duration_seconds: number;
  validated_interval_end_seconds: number | null;
  initial_pre_maneuver_state: OrbitalStateVector;
  initial_post_maneuver_state: OrbitalStateVector;
  delta_v: ManeuverDeltaVSummary;
  baseline_numerical_trajectory: TrajectorySamples;
  maneuvered_numerical_trajectory: TrajectorySamples;
  sgp4_reference_trajectory: TrajectorySamples | null;
  maneuver_induced_deviations: DeviationMetrics | null;
  model_disagreement: ModelDisagreementReport;
  numerical_diagnostics: NumericalDiagnosticsReport;
  integration_status: string;
  suitability_status: string;
  orbital_epoch_utc: string | null;
  retrieved_at_utc: string;
  data_source_status: DataSourceStatus;
  freshness: DataFreshness;
  warnings: string[];
  scientific_limitations: string[];
}

export interface PublicResultEnvelope {
  result_id: string;
  result_type: 'optimization' | 'secondary_screening' | 'final_assessment' | string;
  expires_at_utc: string;
  estimated_bytes?: number;
  final_assessment_result?: FinalManeuverAssessmentResponse | null;
}

export interface SessionCreateResponse {
  session_id: string;
  context_version: number;
  created_at_utc: string;
  expires_at_utc: string;
  security_note: string;
}

export interface ConversationTurnRecord {
  turn_index: number;
  timestamp_utc: string;
  user_query: string;
  intent: string;
  outcome_status: string;
  assistant_summary: string;
  referenced_norad_ids: number[];
  conjunction_event_id: string | null;
  maneuver_result_id: string | null;
}

export interface SessionContextState {
  session_id: string;
  context_version: number;
  created_at_utc: string;
  updated_at_utc: string;
  expires_at_utc: string;
  selected_norad_ids: number[];
  primary_norad_id: number | null;
  secondary_norad_id: number | null;
  selected_conjunction_event_id: string | null;
  dataset_id: string | null;
  selected_maneuver_result_ids: string[];
  primary_maneuver_result_id: string | null;
  turns: ConversationTurnRecord[];
}

export interface TrustedFact {
  fact_id: string;
  category: string;
  label: string;
  value: string;
  unit: string | null;
  numeric_value: number | null;
  timestamp_utc: string | null;
  norad_id: number | null;
  source_service: string;
}

export interface GroundedModelPayload {
  summary: string;
  explanation: string;
  referenced_fact_ids: string[];
  referenced_evidence_ids: string[];
  supported_interpretation: string[];
  uncertainty_and_limitations: string[];
  missing_information: string[];
}

export interface CitationRecord {
  citation_id: string;
  chunk_id: string;
  doc_id: string;
  doc_title: string;
  doc_version: string;
  source_authority: string;
  document_type: string;
  official_url: string | null;
  page_start: number | null;
  page_end: number | null;
  heading_path: string[];
  supporting_text: string;
}

export interface DecisionSupportRequest {
  user_query: string;
  session_id?: string | null;
  expected_context_version?: number | null;
  explicit_norad_ids?: number[];
  explicit_conjunction_event_id?: string | null;
  explicit_dataset_id?: string | null;
  explicit_maneuver_result_ids?: string[];
  include_rag_evidence?: boolean;
  allow_llm_interpretation?: boolean;
  allow_historical_snapshot?: boolean;
}

export interface DecisionSupportResponse {
  schema_version: string;
  request_id: string;
  session_id: string;
  context_version: number;
  generated_at_utc: string;
  resolved_intent: string;
  outcome_status: string;
  direct_answer: string;
  authoritative_facts: TrustedFact[];
  ai_interpretation: GroundedModelPayload | null;
  risk_summary: {
    risk_score: number | null;
    risk_classification: RiskLevel | null;
    data_confidence_level: DataConfidenceLevel | null;
    recommended_action_code: string | null;
    recommended_priority: string | null;
    is_heuristic_risk_score: boolean;
    pc_available: boolean;
    pc_unavailability_reason: string;
    is_upcoming_conjunction: boolean | null;
  } | null;
  modeled_constraint_outcome: {
    result_id: string;
    final_status: string;
    modeled_constraints_met: boolean;
    operationally_approved: boolean;
    reason_codes: string[];
  } | null;
  resolved_citations: CitationRecord[];
  suggested_next_steps: string[];
  missing_information: string[];
  uncertainty_and_limitations: string[];
  physics_completeness: string;
  evidence_sufficiency: string;
  validation_status: string;
  is_abstention: boolean;
  warnings: string[];
  error: { code?: string; message?: string } | null;
}

export interface KnowledgeStatusResponse {
  state: string;
  corpus_version: string | null;
  processing_id: string | null;
  index_id: string | null;
  embedding_model_provisioned: boolean;
  reranker_model_provisioned: boolean;
  models_loaded: boolean;
  eligible_chunks_count: number | null;
  warnings: string[];
}

export interface RetrievedEvidenceItem {
  evidence_id: string;
  rank: number;
  chunk_id: string;
  semantic_rank?: number | null;
  lexical_rank?: number | null;
  bm25_score?: number | null;
  rrf_score?: number | null;
  reranker_raw_score?: number | null;
  final_score: number;
  citation: CitationRecord;
}

export interface KnowledgeRetrievalResponse {
  evidence_contract_version: string;
  original_query: string;
  normalized_query: string;
  query_intent: string;
  actual_retrieval_mode: string;
  sufficiency_state: string;
  degraded: boolean;
  warnings: string[];
  evidence_items: RetrievedEvidenceItem[];
  omitted_relevant_count: number;
  corpus_version: string;
  processing_id: string;
  index_id: string;
  ranking_config_id: string;
  embedding_model_id: string;
  reranker_model_id: string | null;
  timings_ms: Record<string, number>;
  served_from_cache: boolean;
}

