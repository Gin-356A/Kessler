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

export interface AIStatusResponse {
  llm: {
    enabled: boolean;
    provider: string;
    model: string;
    provider_reachable?: boolean | null;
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
