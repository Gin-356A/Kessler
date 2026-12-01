import { apiFetchJson } from '@/api/client';
import { frontendEnv } from '@/lib/env';
import type {
  AIStatusResponse,
  HealthResponse,
  OrbitPredictionResponse,
  OrbitPositionsResponse,
  SatelliteCategory,
  SatelliteListResponse,
  SatelliteRecord,
  SatelliteSummaryResponse,
  SingleOrbitPositionResponse,
} from '@/types/api';

const isRecord = (v: unknown): v is Record<string, unknown> => Boolean(v && typeof v === 'object');

const isHealthResponse = (v: unknown): v is HealthResponse =>
  isRecord(v) && typeof v.application === 'string' && typeof v.status === 'string';

const isSummaryResponse = (v: unknown): v is SatelliteSummaryResponse =>
  isRecord(v) && typeof v.total_tracked === 'number' && typeof v.iss_count === 'number';

const isSatelliteListResponse = (v: unknown): v is SatelliteListResponse =>
  isRecord(v) && typeof v.total === 'number' && Array.isArray(v.satellites);

const isOrbitPositionsResponse = (v: unknown): v is OrbitPositionsResponse =>
  isRecord(v) && Array.isArray(v.positions) && typeof v.calculation_timestamp_utc === 'string';

const isSingleOrbitPositionResponse = (v: unknown): v is SingleOrbitPositionResponse =>
  isRecord(v) && typeof v.norad_cat_id === 'number' && isRecord(v.geographic);

const isOrbitPredictionResponse = (v: unknown): v is OrbitPredictionResponse =>
  isRecord(v) && typeof v.norad_cat_id === 'number' && Array.isArray(v.trajectory);

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const healthPath = frontendEnv.apiBaseUrl ? '/' : '/health';
  return apiFetchJson<HealthResponse>(healthPath, { signal, timeoutMs: 8000, validate: isHealthResponse });
}

export function fetchSatelliteSummary(signal?: AbortSignal): Promise<SatelliteSummaryResponse> {
  return apiFetchJson<SatelliteSummaryResponse>('/api/satellites/summary', {
    signal,
    timeoutMs: 12000,
    validate: isSummaryResponse,
  });
}

export function fetchSatellites(
  params: { category?: SatelliteCategory; limit?: number } = {},
  signal?: AbortSignal,
): Promise<SatelliteListResponse> {
  const qs = new URLSearchParams();
  if (params.category) qs.set('category', params.category);
  if (params.limit !== undefined) qs.set('limit', String(params.limit));
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  return apiFetchJson<SatelliteListResponse>(`/api/satellites${suffix}`, {
    signal,
    timeoutMs: 20000,
    validate: isSatelliteListResponse,
  });
}

export function fetchSatelliteByNorad(noradId: number, signal?: AbortSignal): Promise<SatelliteRecord> {
  return apiFetchJson<SatelliteRecord>(`/api/satellites/${noradId}`, { signal, timeoutMs: 10000 });
}

export function fetchOrbitPositions(
  params: { category?: SatelliteCategory; limit?: number; at?: string | null } = {},
  signal?: AbortSignal,
): Promise<OrbitPositionsResponse> {
  const qs = new URLSearchParams();
  if (params.category) qs.set('category', params.category);
  if (params.limit !== undefined) qs.set('limit', String(params.limit));
  if (params.at) qs.set('at', params.at);
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  return apiFetchJson<OrbitPositionsResponse>(`/api/orbits/positions${suffix}`, {
    signal,
    timeoutMs: 25000,
    validate: isOrbitPositionsResponse,
  });
}

export function fetchSingleOrbitPosition(
  noradId: number,
  at?: string | null,
  signal?: AbortSignal,
): Promise<SingleOrbitPositionResponse> {
  const qs = new URLSearchParams();
  if (at) qs.set('at', at);
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  return apiFetchJson<SingleOrbitPositionResponse>(`/api/orbits/${noradId}/position${suffix}`, {
    signal,
    timeoutMs: 12000,
    validate: isSingleOrbitPositionResponse,
  });
}

export function fetchOrbitTrajectory(
  params: { noradId: number; startTime?: string | null; durationHours: number; stepSeconds: number },
  signal?: AbortSignal,
): Promise<OrbitPredictionResponse> {
  const qs = new URLSearchParams();
  if (params.startTime) qs.set('start_time', params.startTime);
  qs.set('duration_hours', String(params.durationHours));
  qs.set('step_seconds', String(params.stepSeconds));
  return apiFetchJson<OrbitPredictionResponse>(`/api/orbits/${params.noradId}/trajectory?${qs.toString()}`, {
    signal,
    timeoutMs: 25000,
    validate: isOrbitPredictionResponse,
  });
}

export function fetchAiStatus(signal?: AbortSignal): Promise<AIStatusResponse> {
  return apiFetchJson<AIStatusResponse>('/api/ai/status?probe_provider=false', { signal, timeoutMs: 8000 });
}
