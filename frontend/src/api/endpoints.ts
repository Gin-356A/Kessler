import { apiFetchJson } from '@/api/client';
import { frontendEnv } from '@/lib/env';
import type {
  AIStatusResponse,
  BatchRiskAssessmentResponse,
  CollisionScreenResponse,
  DecisionSupportRequest,
  DecisionSupportResponse,
  FinalManeuverAssessmentRequest,
  FinalManeuverAssessmentResponse,
  HealthResponse,
  KnowledgeRetrievalResponse,
  KnowledgeStatusResponse,
  LatestCollisionSummaryResponse,
  ManeuverSimulationResult,
  OrbitPredictionResponse,
  OrbitPositionsResponse,
  PublicManeuverOptimizeRequest,
  PublicManeuverOptimizeResponse,
  PublicManeuverSimulateRequest,
  PublicResultEnvelope,
  ReadinessResponse,
  SatelliteCategory,
  SatelliteListResponse,
  SatelliteRecord,
  SatelliteSummaryResponse,
  ScreeningMode,
  SessionContextState,
  SessionCreateResponse,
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

export function fetchReadiness(signal?: AbortSignal): Promise<ReadinessResponse> {
  return apiFetchJson<ReadinessResponse>('/ready', { signal, timeoutMs: 8000 });
}

export function fetchCollisionSummary(signal?: AbortSignal): Promise<LatestCollisionSummaryResponse> {
  return apiFetchJson<LatestCollisionSummaryResponse>('/api/collisions/summary', { signal, timeoutMs: 10000 });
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

export function fetchCollisionScreen(
  params: {
    mode: ScreeningMode;
    startTime?: string | null;
    horizonHours?: number;
    coarseStepSeconds?: number;
    thresholdKm?: number;
    targetNoradId?: number | null;
    category?: SatelliteCategory | null;
    limit?: number;
  },
  signal?: AbortSignal,
): Promise<CollisionScreenResponse> {
  const qs = new URLSearchParams();
  qs.set('mode', params.mode);
  if (params.startTime) qs.set('start_time', params.startTime);
  if (params.horizonHours !== undefined) qs.set('horizon_hours', String(params.horizonHours));
  if (params.coarseStepSeconds !== undefined) qs.set('coarse_step_seconds', String(params.coarseStepSeconds));
  if (params.thresholdKm !== undefined) qs.set('threshold_km', String(params.thresholdKm));
  if (params.mode === 'single_vs_all' && params.targetNoradId) {
    qs.set('target_norad_id', String(params.targetNoradId));
  }
  if (params.category) qs.set('category', params.category);
  if (params.limit !== undefined) qs.set('limit', String(params.limit));
  return apiFetchJson<CollisionScreenResponse>(`/api/collisions/screen?${qs.toString()}`, {
    signal,
    timeoutMs: 35000,
  });
}

const COLLISION_SESSION_STORAGE_KEY = 'kessler.collision_client_session_v1';
let fallbackCollisionSessionId: string | null = null;

export function getCollisionClientSessionId(): string {
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) {
      const existing = window.sessionStorage.getItem(COLLISION_SESSION_STORAGE_KEY);
      if (existing && existing.trim().length > 0) {
        return existing;
      }
      const created =
        typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
          ? crypto.randomUUID()
          : `sess_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
      window.sessionStorage.setItem(COLLISION_SESSION_STORAGE_KEY, created);
      return created;
    }
  } catch {
    // Ignore storage access errors in restricted environments
  }
  if (!fallbackCollisionSessionId) {
    fallbackCollisionSessionId = `sess_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
  }
  return fallbackCollisionSessionId;
}

export function fetchCollisionCapabilities(signal?: AbortSignal) {
  return apiFetchJson<import('../types/api').CollisionCapabilitiesResponse>(
    '/api/collisions/capabilities',
    {
      signal,
      timeoutMs: 5000,
    },
  );
}

export function submitCollisionJob(
  params: {
    mode?: ScreeningMode;
    startTime?: string;
    horizonHours?: number;
    coarseStepSeconds?: number;
    thresholdKm?: number;
    targetNoradId?: number;
    category?: string;
    limit?: number;
    idempotencyKey?: string;
  },
  signal?: AbortSignal,
) {
  const sessionId = getCollisionClientSessionId();
  return apiFetchJson<import('../types/api').CollisionJobStatusResponse>('/api/collisions/jobs', {
    method: 'POST',
    headers: { 'X-Kessler-Session-Id': sessionId },
    body: {
      mode: params.mode,
      start_time: params.startTime,
      horizon_hours: params.horizonHours,
      coarse_step_seconds: params.coarseStepSeconds,
      threshold_km: params.thresholdKm,
      target_norad_id: params.targetNoradId,
      category: params.category,
      limit: params.limit,
      idempotency_key: params.idempotencyKey,
      session_id: sessionId,
    },
    signal,
    timeoutMs: 15000,
  });
}

export function fetchCollisionJobStatus(jobId: string, signal?: AbortSignal) {
  const sessionId = getCollisionClientSessionId();
  return apiFetchJson<import('../types/api').CollisionJobStatusResponse>(
    `/api/collisions/jobs/${encodeURIComponent(jobId)}`,
    {
      headers: { 'X-Kessler-Session-Id': sessionId },
      signal,
      timeoutMs: 10000,
    },
  );
}

export function cancelCollisionJob(jobId: string, signal?: AbortSignal) {
  const sessionId = getCollisionClientSessionId();
  return apiFetchJson<import('../types/api').CollisionJobStatusResponse>(
    `/api/collisions/jobs/${encodeURIComponent(jobId)}/cancel`,
    {
      method: 'POST',
      headers: { 'X-Kessler-Session-Id': sessionId },
      signal,
      timeoutMs: 10000,
    },
  );
}

export function fetchCollisionJobResult(jobId: string, signal?: AbortSignal) {
  const sessionId = getCollisionClientSessionId();
  return apiFetchJson<CollisionScreenResponse>(
    `/api/collisions/jobs/${encodeURIComponent(jobId)}/result`,
    {
      headers: { 'X-Kessler-Session-Id': sessionId },
      signal,
      timeoutMs: 60000,
    },
  );
}

export function assessConjunctionRisk(
  params: { conjunctionEventIds: string[]; referenceTimeUtc?: string | null },
  signal?: AbortSignal,
): Promise<BatchRiskAssessmentResponse> {
  return apiFetchJson<BatchRiskAssessmentResponse>('/api/risk/assess', {
    method: 'POST',
    body: {
      conjunction_event_ids: params.conjunctionEventIds,
      ...(params.referenceTimeUtc ? { reference_time_utc: params.referenceTimeUtc } : {}),
    },
    signal,
    timeoutMs: 20000,
  });
}

export function assessManeuver(
  request: FinalManeuverAssessmentRequest,
  signal?: AbortSignal,
): Promise<FinalManeuverAssessmentResponse> {
  return apiFetchJson<FinalManeuverAssessmentResponse>('/api/maneuvers/assess', {
    method: 'POST',
    body: request,
    signal,
    timeoutMs: 65000,
  });
}

export function optimizeManeuver(
  request: PublicManeuverOptimizeRequest,
  signal?: AbortSignal,
): Promise<PublicManeuverOptimizeResponse> {
  return apiFetchJson<PublicManeuverOptimizeResponse>('/api/maneuvers/optimize', {
    method: 'POST',
    body: request,
    signal,
    timeoutMs: 45000,
  });
}

export function simulateManeuver(
  request: PublicManeuverSimulateRequest,
  signal?: AbortSignal,
): Promise<ManeuverSimulationResult> {
  return apiFetchJson<ManeuverSimulationResult>('/api/maneuvers/simulate', {
    method: 'POST',
    body: request,
    signal,
    timeoutMs: 35000,
  });
}

export function fetchManeuverResult(resultId: string, signal?: AbortSignal): Promise<PublicResultEnvelope> {
  return apiFetchJson<PublicResultEnvelope>(`/api/maneuvers/results/${encodeURIComponent(resultId)}`, {
    signal,
    timeoutMs: 10000,
  });
}

export function createAiSession(signal?: AbortSignal): Promise<SessionCreateResponse> {
  return apiFetchJson<SessionCreateResponse>('/api/ai/sessions', {
    method: 'POST',
    signal,
    timeoutMs: 10000,
  });
}

export function getAiSession(sessionId: string, signal?: AbortSignal): Promise<SessionContextState> {
  return apiFetchJson<SessionContextState>(`/api/ai/sessions/${encodeURIComponent(sessionId)}`, {
    signal,
    timeoutMs: 10000,
  });
}

export function resetAiSession(
  sessionId: string,
  expectedContextVersion?: number | null,
  signal?: AbortSignal,
): Promise<SessionContextState> {
  return apiFetchJson<SessionContextState>(`/api/ai/sessions/${encodeURIComponent(sessionId)}/reset`, {
    method: 'POST',
    body: expectedContextVersion ? { expected_context_version: expectedContextVersion } : {},
    signal,
    timeoutMs: 10000,
  });
}

export function deleteAiSession(
  sessionId: string,
  signal?: AbortSignal,
): Promise<{ deleted: boolean; session_id: string }> {
  return apiFetchJson<{ deleted: boolean; session_id: string }>(`/api/ai/sessions/${encodeURIComponent(sessionId)}`, {
    method: 'DELETE',
    signal,
    timeoutMs: 10000,
  });
}

export function sendAiChat(
  request: DecisionSupportRequest,
  signal?: AbortSignal,
): Promise<DecisionSupportResponse> {
  return apiFetchJson<DecisionSupportResponse>('/api/ai/chat', {
    method: 'POST',
    body: request,
    signal,
    timeoutMs: 55000,
  });
}

export function fetchKnowledgeStatus(signal?: AbortSignal): Promise<KnowledgeStatusResponse> {
  return apiFetchJson<KnowledgeStatusResponse>('/api/knowledge/status', { signal, timeoutMs: 8000 });
}

export function retrieveKnowledgeEvidence(
  params: {
    query: string;
    top_k?: number;
    mode?: 'hybrid_reranked' | 'hybrid_rrf' | 'semantic_only' | 'lexical_only';
  },
  signal?: AbortSignal,
): Promise<KnowledgeRetrievalResponse> {
  return apiFetchJson<KnowledgeRetrievalResponse>('/api/knowledge/retrieve', {
    method: 'POST',
    body: {
      query: params.query,
      top_k: params.top_k ?? 5,
      ...(params.mode ? { mode: params.mode } : {}),
    },
    signal,
    timeoutMs: 25000,
  });
}
