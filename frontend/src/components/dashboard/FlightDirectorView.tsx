import { useState } from 'react';
import { SafeMarkdown } from '@/components/common/SafeMarkdown';
import { motion, useReducedMotion } from 'framer-motion';
import {
  Activity,
  AlertTriangle,
  BookOpen,
  Bot,
  Crosshair,
  Database,
  ExternalLink,
  Navigation,
  RefreshCw,
  Search,
  Send,
  ShieldAlert,
  Trash2,
} from 'lucide-react';
import { KesslerApiError } from '@/api/client';
import {
  createAiSession,
  deleteAiSession,
  getAiSession,
  getCollisionClientSessionId,
  resetAiSession,
  retrieveKnowledgeEvidence,
  sendAiChat,
} from '@/api/endpoints';
import { CesiumGlobe } from '@/components/globe/CesiumGlobe';
import { GlobeErrorBoundary } from '@/components/globe/GlobeErrorBoundary';
import { PageOrbitalBackdrop } from '@/components/ui/PageOrbitalBackdrop';
import { MOTION_EASE } from '@/components/ui/motion';
import { Badge, Button, Input } from '@/components/ui/primitives';
import { formatUtcTimestamp, isValidGeographicPosition } from '@/lib/coordinates';
import { cn } from '@/lib/utils';
import { useMissionControl } from '@/state/missionControlContext';
import type {
  AIStatusResponse,
  KnowledgeRetrievalResponse,
  KnowledgeStatusResponse,
  LatestCollisionSummaryResponse,
  OrbitPredictionResponse,
  OrbitalPosition,
  ReadinessResponse,
  SatelliteRecord,
} from '@/types/api';

const QUICK_PROMPTS = [
  'Summarize the current orbital state and data freshness for the selected satellite.',
  'Explain the predicted close-approach geometry and risk classification for the active conjunction.',
  'What are NASA conjunction assessment best practices and limitations for TLE/OMM data?',
];

const SIMULATION_QUICK_PROMPTS = [
  'Explain this encounter and why it is classified at this risk level.',
  'Analyze the avoidance maneuver and compare before and after miss distance.',
  'What are the scientific limitations and missing operational data in this simulation?',
];

export function FlightDirectorView({
  aiStatus,
  knowledgeStatus,
  readiness,
  collisionSummary,
  selectedRecord,
  selectedPosition,
  trajectory,
  positions = [],
  warnings = [],
}: {
  aiStatus?: AIStatusResponse;
  knowledgeStatus?: KnowledgeStatusResponse;
  readiness?: ReadinessResponse;
  collisionSummary?: LatestCollisionSummaryResponse;
  selectedRecord?: SatelliteRecord;
  selectedPosition?: OrbitalPosition;
  trajectory?: OrbitPredictionResponse;
  positions?: readonly OrbitalPosition[];
  warnings?: readonly string[];
}) {
  const {
    selectedNoradId,
    conjunctionContext,
    maneuverLink,
    datasetIdentity,
    flightDirectorContext,
    setFlightDirectorContext,
    flightDirectorTurns,
    setFlightDirectorTurns,
    setActiveTab,
    triggerFlyTo,
    trackSelected,
    setTrackSelected,
    latestScreening,
    latestSimulationScenario,
    latestSimulationAvoidance,
    simulationAiContext,
    setSimulationAiContext,
    setLatestSimulationAiResponse,
  } = useMissionControl();

  const prefersReduced = useReducedMotion();
  const [railTab, setRailTab] = useState<'context' | 'knowledge'>('context');
  const [queryInput, setQueryInput] = useState('');
  const [bindSatellite, setBindSatellite] = useState(true);
  const [bindConjunction, setBindConjunction] = useState(true);
  const [bindManeuver, setBindManeuver] = useState(true);
  const [includeRag, setIncludeRag] = useState(true);
  const [allowLlm, setAllowLlm] = useState(true);
  const [isSending, setIsSending] = useState(false);
  const [progressStage, setProgressStage] = useState<'idle' | 'session' | 'computing' | 'conflict'>('idle');
  const [sessionBusy, setSessionBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [conflictNotice, setConflictNotice] = useState<string | null>(null);

  const [kbQuery, setKbQuery] = useState('');
  const [kbLoading, setKbLoading] = useState(false);
  const [kbError, setKbError] = useState<string | null>(null);
  const [kbResult, setKbResult] = useState<KnowledgeRetrievalResponse | null>(null);

  const llmModelName = aiStatus?.llm.model_id ?? aiStatus?.llm.model ?? 'Configured';
  const assessment = latestScreening?.summary ?? collisionSummary?.summary;
  const activeEventCount = assessment?.total_events_detected ?? assessment?.returned_events ?? 0;

  const ensureSession = async (): Promise<{ sessionId: string; contextVersion: number }> => {
    if (flightDirectorContext.sessionId && flightDirectorContext.contextVersion) {
      return {
        sessionId: flightDirectorContext.sessionId,
        contextVersion: flightDirectorContext.contextVersion,
      };
    }
    const created = await createAiSession();
    setFlightDirectorContext({
      sessionId: created.session_id,
      contextVersion: created.context_version,
    });
    return {
      sessionId: created.session_id,
      contextVersion: created.context_version,
    };
  };

  const handleSubmit = async (promptText?: string) => {
    const q = (promptText ?? queryInput).trim();
    if (!q || isSending) return;

    setErrorMsg(null);
    setConflictNotice(null);
    setIsSending(true);
    setProgressStage('session');
    try {
      let session = await ensureSession();
      setProgressStage('computing');
      const activeSimId = simulationAiContext?.scenarioId ?? latestSimulationScenario?.scenario_id ?? null;
      const boundDataset = bindConjunction && conjunctionContext.eventId ? conjunctionContext.datasetId
        : bindManeuver && maneuverLink.resultId ? maneuverLink.datasetId : datasetIdentity;
      const buildReq = (sessId: string, ver: number) => ({
        user_query: q,
        session_id: sessId,
        expected_context_version: ver,
        ...(bindSatellite && selectedNoradId ? { explicit_norad_ids: [selectedNoradId] } : {}),
        ...(bindConjunction && conjunctionContext.eventId
          ? { explicit_conjunction_event_id: conjunctionContext.eventId }
          : {}),
        ...(bindManeuver && maneuverLink.resultId ? { explicit_maneuver_result_ids: [maneuverLink.resultId] } : {}),
        ...(boundDataset ? { explicit_dataset_id: boundDataset } : {}),
        ...(activeSimId
          ? {
              simulation_scenario_id: activeSimId,
              simulation_session_id: getCollisionClientSessionId(),
              ...(simulationAiContext?.scenarioVersion
                ? { expected_simulation_version: simulationAiContext.scenarioVersion }
                : {}),
              ...(simulationAiContext?.avoidanceVersion
                ? { expected_avoidance_version: simulationAiContext.avoidanceVersion }
                : {}),
            }
          : {}),
        include_rag_evidence: includeRag,
        allow_llm_interpretation: allowLlm,
        allow_historical_snapshot: true,
      });

      let resp;
      try {
        resp = await sendAiChat(buildReq(session.sessionId, session.contextVersion));
      } catch (err) {
        if (err instanceof KesslerApiError && err.isConflict) {
          setProgressStage('conflict');
          const latest = await getAiSession(session.sessionId);
          session = { sessionId: latest.session_id, contextVersion: latest.context_version };
          setFlightDirectorContext(session);
          setConflictNotice(
            `Session state changed elsewhere (HTTP 409). Synced context version to v${latest.context_version} and resubmitted.`,
          );
          setProgressStage('computing');
          resp = await sendAiChat(buildReq(session.sessionId, session.contextVersion));
        } else {
          throw err;
        }
      }

      setFlightDirectorContext({
        sessionId: resp.session_id,
        contextVersion: resp.context_version,
      });
      if (resp.simulation_evidence) {
        setLatestSimulationAiResponse(resp);
      }
      setFlightDirectorTurns((prev) => [
        ...prev,
        {
          id: resp.request_id,
          query: q,
          response: resp,
          timestampUtc: resp.generated_at_utc,
        },
      ]);
      if (!promptText) setQueryInput('');
    } catch (err) {
      const msg =
        err instanceof KesslerApiError
          ? err.isRateLimited
            ? `${err.detail || 'Flight Director capacity busy'} (HTTP 429). Wait ${err.retryAfterSeconds ?? 5}s before sending again.`
            : err.isConflict
              ? 'Session version conflict (HTTP 409). Reset session or inspect latest state before retrying.'
              : err.detail
          : err instanceof Error
            ? err.message
            : 'Flight Director request failed.';
      setErrorMsg(msg);
      setFlightDirectorTurns((prev) => [
        ...prev,
        {
          id: `err-${Date.now()}`,
          query: q,
          error: msg,
          timestampUtc: new Date().toISOString(),
        },
      ]);
    } finally {
      setIsSending(false);
      setProgressStage('idle');
    }
  };

  const handleResetSession = async () => {
    if (!flightDirectorContext.sessionId) return;
    setSessionBusy(true);
    setErrorMsg(null);
    setConflictNotice(null);
    try {
      const reset = await resetAiSession(flightDirectorContext.sessionId, flightDirectorContext.contextVersion);
      setFlightDirectorContext({ sessionId: reset.session_id, contextVersion: reset.context_version });
      setFlightDirectorTurns([]);
    } catch (err) {
      if (err instanceof KesslerApiError && err.isConflict) {
        try {
          const latest = await getAiSession(flightDirectorContext.sessionId);
          setFlightDirectorContext({ sessionId: latest.session_id, contextVersion: latest.context_version });
          setConflictNotice(`Session version updated to v${latest.context_version} after HTTP 409; retry reset if needed.`);
        } catch {
          setErrorMsg('Session conflict (409) occurred while resetting.');
        }
      } else {
        setErrorMsg(err instanceof Error ? err.message : 'Failed to reset session.');
      }
    } finally {
      setSessionBusy(false);
    }
  };

  const handleDeleteSession = async () => {
    if (!flightDirectorContext.sessionId) {
      setFlightDirectorTurns([]);
      return;
    }
    setSessionBusy(true);
    setErrorMsg(null);
    setConflictNotice(null);
    try {
      await deleteAiSession(flightDirectorContext.sessionId);
      setFlightDirectorContext({ sessionId: null, contextVersion: null });
      setFlightDirectorTurns([]);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to delete session.');
    } finally {
      setSessionBusy(false);
    }
  };

  const handleKnowledgeSearch = async () => {
    const q = kbQuery.trim();
    if (!q || kbLoading) return;
    setKbError(null);
    setKbLoading(true);
    try {
      const preferredMode = knowledgeStatus?.embedding_model_provisioned
        ? 'hybrid_reranked'
        : 'lexical_only';
      const res = await retrieveKnowledgeEvidence({
        query: q,
        top_k: 5,
        mode: preferredMode,
      });
      setKbResult(res);
    } catch (err) {
      setKbError(err instanceof Error ? err.message : 'Knowledge retrieval failed.');
    } finally {
      setKbLoading(false);
    }
  };

  return (
    <div id="main-workspace" className="relative flex-1 airglow-canvas flex flex-col">
      <PageOrbitalBackdrop variant="flight-director" />

      <div className="relative z-10 mx-auto flex w-full max-w-[1600px] flex-1 flex-col gap-6 px-4 py-6 md:px-8">
        {/* Operational Readiness Header */}
        <section className="glass-panel rounded-2xl overflow-hidden">
          <div className="px-6 py-5 flex flex-wrap items-end justify-between gap-4 border-b border-[#0B1220]/12">
            <div className="max-w-2xl space-y-1.5">
              <h1 className="font-display text-2xl sm:text-3xl font-semibold tracking-tight text-[#0B1220]">
                Flight Director console
              </h1>
              <p className="text-base text-[#3B4558]">
                Deterministic physics answers anchored cleanly to the selected spacecraft, encounter context, and NASA CARA guidelines.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <Badge tone={flightDirectorContext.sessionId ? 'periwinkle' : 'neutral'}>
                {flightDirectorContext.sessionId
                  ? `Session v${flightDirectorContext.contextVersion ?? 1}`
                  : 'No active session'}
              </Badge>
              <Badge tone={aiStatus?.llm.enabled ? 'mint' : 'amber'}>
                {aiStatus ? (aiStatus.llm.enabled ? `AI: ${llmModelName}` : 'Physics-only mode (AI off)') : 'AI status pending'}
              </Badge>
              <Badge tone="neutral">
                Handbooks: {knowledgeStatus?.eligible_chunks_count ?? '—'} excerpts
              </Badge>
              <Button
                variant="default"
                disabled={sessionBusy || !flightDirectorContext.sessionId}
                title={!flightDirectorContext.sessionId ? 'Start a Flight Director query before resetting session context' : 'Reset conversation turns'}
                onClick={handleResetSession}
              >
                <RefreshCw className="h-4 w-4" aria-hidden="true" />
                <span>Reset</span>
              </Button>
              <Button variant="ghost" disabled={sessionBusy} onClick={handleDeleteSession}>
                <Trash2 className="h-4 w-4" aria-hidden="true" />
                <span>Clear</span>
              </Button>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-[#0B1220]/12 text-base">
            <div className="px-5 md:px-6 py-4 flex items-center justify-between gap-3">
              <div>
                <div className="text-sm text-[#3B4558]">System status</div>
                <div className="mt-0.5 font-semibold text-[#0B1220] tabular-nums">
                  {readiness ? `${readiness.status} (${readiness.total_tracked} tracked)` : 'Checking status...'}
                </div>
              </div>
              <Activity className="h-4 w-4 text-[#0B1220] shrink-0" aria-hidden="true" />
            </div>

            <div className="px-5 md:px-6 py-4 flex items-center justify-between gap-3">
              <div>
                <div className="text-sm text-[#3B4558]">Orbit feed</div>
                <div className="mt-0.5 font-semibold text-[#0B1220]">
                  {readiness?.data_source_status ?? (warnings.length > 0 ? 'With warnings' : 'Nominal')}
                </div>
              </div>
              <Badge tone={warnings.length > 0 ? 'amber' : 'mint'}>
                {warnings.length > 0 ? `${warnings.length} warn` : 'Nominal'}
              </Badge>
            </div>

            <div className="px-5 md:px-6 py-4 flex items-center justify-between gap-3">
              <div>
                <div className="text-sm text-[#3B4558]">Screening state</div>
                <div className="mt-0.5 font-semibold text-[#946200] tabular-nums">
                  {assessment && assessment.completeness !== 'complete' ? 'Incomplete screening' :
                    assessment?.is_truncated ? `${assessment.returned_events} of ${activeEventCount} encounters loaded` :
                    activeEventCount > 0 ? `${activeEventCount} encounters` : collisionSummary?.has_completed_screening ? '0 crossings' : 'No sweep yet'}
                </div>
              </div>
              <Button variant="ghost" onClick={() => setActiveTab('conjunctions')}>
                Inspect
              </Button>
            </div>

            <div className="px-5 md:px-6 py-4 flex items-center justify-between gap-3">
              <div className="min-w-0">
                <div className="text-sm text-[#3B4558]">Bound spacecraft</div>
                <div className="mt-0.5 font-semibold text-[#946200] truncate max-w-[190px]">
                  {selectedRecord ? `${selectedRecord.object_name}` : selectedNoradId ? `NORAD ${selectedNoradId}` : 'Unbound'}
                </div>
              </div>
              <ShieldAlert className="h-4 w-4 text-[#0B1220] shrink-0" aria-hidden="true" />
            </div>
          </div>

          {conflictNotice ? (
            <div
              role="status"
              className="flex flex-wrap items-center justify-between gap-2 border-t border-[#946200]/30 bg-[#FEF7E6] px-6 py-3 text-base text-[#7A5000]"
            >
              <span>{conflictNotice}</span>
              <Button variant="ghost" onClick={() => setConflictNotice(null)}>
                Dismiss
              </Button>
            </div>
          ) : null}
        </section>

        {/* Left Target Drawer & Main Briefing Stream */}
        <div className="flex-1 grid grid-cols-1 lg:grid-cols-[380px_1fr] gap-6 items-start">
          <aside className="glass-panel-dense rounded-2xl flex flex-col divide-y divide-[#0B1220]/12 overflow-hidden">
            <div>
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#0B1220]/12 px-4 py-3">
                <div className="flex items-center gap-2 text-base">
                  <Crosshair className="h-4 w-4 text-[#0B1220]" aria-hidden="true" />
                  <span className="font-semibold text-[#0B1220]">Tactical target view</span>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <Button
                    variant={trackSelected ? 'activeGlass' : 'ghost'}
                    disabled={selectedNoradId === null}
                    title={selectedNoradId === null ? 'Select a satellite in Orbital Picture or ask about a NORAD ID first' : 'Lock camera on selected satellite'}
                    onClick={() => setTrackSelected(!trackSelected)}
                    aria-pressed={trackSelected}
                  >
                    {trackSelected ? 'Locked' : 'Track'}
                  </Button>
                  <Button
                    variant="ghost"
                    disabled={selectedNoradId === null}
                    title={selectedNoradId === null ? 'Select a satellite first to fly camera' : 'Fly camera to selected satellite'}
                    onClick={triggerFlyTo}
                  >
                    <Navigation className="h-4 w-4 text-[#0B1220]" aria-hidden="true" />
                    <span>Fly</span>
                  </Button>
                  <Button variant="default" onClick={() => setActiveTab('earth-orbit')}>
                    Orbital Picture
                  </Button>
                </div>
              </div>

              <div className="relative flex min-h-[250px] bg-[#FFFFFF]">
                <GlobeErrorBoundary>
                  <CesiumGlobe
                    viewVariant="compact"
                    positions={positions}
                    trajectory={trajectory}
                    className="min-h-[250px]"
                  />
                </GlobeErrorBoundary>
              </div>

              {selectedPosition && isValidGeographicPosition(selectedPosition.geographic) ? (
                <div className="grid grid-cols-2 divide-x divide-y divide-[#0B1220]/12 border-t border-[#0B1220]/12 text-sm tabular-nums">
                  <div className="px-4 py-2.5">
                    <span className="text-[#3B4558] block">Altitude</span>
                    <span className="text-base text-[#946200] font-semibold">{selectedPosition.geographic.altitude_km.toFixed(1)} km</span>
                  </div>
                  <div className="px-4 py-2.5">
                    <span className="text-[#3B4558] block">Velocity</span>
                    <span className="text-base text-[#0B1220] font-semibold">{selectedPosition.velocity.speed_km_s.toFixed(2)} km/s</span>
                  </div>
                  <div className="px-4 py-2.5">
                    <span className="text-[#3B4558] block">Latitude</span>
                    <span className="text-base text-[#0B1220] font-medium">{selectedPosition.geographic.latitude_deg.toFixed(2)}°</span>
                  </div>
                  <div className="px-4 py-2.5">
                    <span className="text-[#3B4558] block">Longitude</span>
                    <span className="text-base text-[#0B1220] font-medium">{selectedPosition.geographic.longitude_deg.toFixed(2)}°</span>
                  </div>
                </div>
              ) : null}
            </div>

            <div role="tablist" aria-label="Inspector mode" className="grid grid-cols-2 gap-1 rounded-2xl bg-[#FFFFFF]/80 border border-[#0B1220]/12 mx-4 my-2 p-1">
              {(
                [
                  ['context', 'Mission bindings'],
                  ['knowledge', 'Handbook search'],
                ] as const
              ).map(([tabKey, label]) => {
                const selected = railTab === tabKey;
                return (
                  <button
                    key={tabKey}
                    type="button"
                    role="tab"
                    aria-selected={selected}
                    onClick={() => setRailTab(tabKey)}
                    className={cn(
                      'glass-control-item min-h-12 h-12 rounded-[14px] px-2 text-sm sm:text-base font-medium cursor-pointer',
                      selected ? 'glass-active-pill text-[#0B1220] font-semibold' : 'text-[#3B4558] hover:text-[#0B1220]',
                    )}
                  >
                    {label}
                  </button>
                );
              })}
            </div>

            {railTab === 'context' ? (
              <div className="divide-y divide-[#0B1220]/12 text-base">
                <section className="p-5 space-y-2">
                  <h2 className="font-semibold text-[#0B1220]">Active entity bindings</h2>
                  <div className="space-y-1 text-[#3B4558]">
                    <label className="min-h-12 flex items-center justify-between gap-2 cursor-pointer">
                      <span className="flex items-center gap-2.5">
                        <input
                          type="checkbox"
                          checked={bindSatellite}
                          onChange={(e) => setBindSatellite(e.target.checked)}
                          className="h-5 w-5 accent-[#0B1220]"
                        />
                        <span>Spacecraft telemetry</span>
                      </span>
                      <span className="text-sm font-medium text-[#0B1220] tabular-nums">
                        {selectedNoradId ? `#${selectedNoradId}` : 'None'}
                      </span>
                    </label>
                    <label className="min-h-12 flex items-center justify-between gap-2 cursor-pointer">
                      <span className="flex items-center gap-2.5">
                        <input
                          type="checkbox"
                          checked={bindConjunction}
                          onChange={(e) => setBindConjunction(e.target.checked)}
                          className="h-5 w-5 accent-[#0B1220]"
                        />
                        <span>Conjunction event</span>
                      </span>
                      <span className="text-sm font-medium text-[#946200] tabular-nums">
                        {conjunctionContext.eventId ? conjunctionContext.eventId.slice(0, 10) : 'None'}
                      </span>
                    </label>
                    <label className="min-h-12 flex items-center justify-between gap-2 cursor-pointer">
                      <span className="flex items-center gap-2.5">
                        <input
                          type="checkbox"
                          checked={bindManeuver}
                          onChange={(e) => setBindManeuver(e.target.checked)}
                          className="h-5 w-5 accent-[#0B1220]"
                        />
                        <span>Maneuver study</span>
                      </span>
                      <span className="text-sm font-medium text-[#0B1220] tabular-nums">
                        {maneuverLink.resultId ? maneuverLink.resultId.slice(0, 10) : 'None'}
                      </span>
                    </label>

                    <div className="border-t border-[#0B1220]/12 pt-2 space-y-1">
                      <label className="min-h-12 flex items-center gap-2.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={includeRag}
                          onChange={(e) => setIncludeRag(e.target.checked)}
                          className="h-5 w-5 accent-[#0B1220]"
                        />
                        <span>Include NASA handbook excerpts</span>
                      </label>
                      <label className="min-h-12 flex items-center gap-2.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={allowLlm}
                          onChange={(e) => setAllowLlm(e.target.checked)}
                          className="h-5 w-5 accent-[#0B1220]"
                        />
                        <span>Include AI summary (optional)</span>
                      </label>
                    </div>
                  </div>
                </section>
              </div>
            ) : (
              <section className="p-5 space-y-3.5">
                <div className="space-y-1">
                  <div className="flex items-center gap-2 text-base font-semibold text-[#0B1220]">
                    <Database className="h-4 w-4 text-[#0B1220]" aria-hidden="true" />
                    <span>Search NASA handbooks</span>
                  </div>
                  <p className="text-sm text-[#3B4558]">
                    Query indexed NASA conjunction assessment handbooks ({knowledgeStatus?.state ?? 'checking'}).
                  </p>
                </div>

                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    void handleKnowledgeSearch();
                  }}
                  className="flex gap-2"
                >
                  <Input
                    value={kbQuery}
                    onChange={(e) => setKbQuery(e.target.value)}
                    placeholder="e.g. screening volume, covariance, SGP4..."
                    aria-label="Search knowledge base"
                  />
                  <Button type="submit" variant="ink" disabled={kbLoading || !kbQuery.trim()}>
                    <Search className="h-4 w-4" aria-hidden="true" />
                    <span>Search</span>
                  </Button>
                </form>

                {kbError ? (
                  <div className="text-sm text-[#C81E4B]">{kbError}</div>
                ) : kbResult ? (
                  <div className="space-y-3">
                    <div className="flex flex-wrap items-center gap-2 text-sm">
                      <Badge tone="neutral">{kbResult.actual_retrieval_mode}</Badge>
                      <Badge tone="neutral">{kbResult.sufficiency_state}</Badge>
                    </div>
                    <div className="scrollable-region max-h-96 overflow-y-auto divide-y divide-[#0B1220]/12 border-t border-[#0B1220]/12">
                      {kbResult.evidence_items.map((item) => (
                        <div key={item.evidence_id} className="py-3 text-sm space-y-1">
                          <div className="flex items-baseline justify-between gap-2">
                            <span className="font-semibold text-[#0B1220]">
                              Rank {item.rank}: {item.citation.doc_title}
                            </span>
                            {item.citation.page_start ? (
                              <span className="text-sm text-[#3B4558] tabular-nums">p. {item.citation.page_start}</span>
                            ) : null}
                          </div>
                          <p className="text-[#3B4558] leading-relaxed">{item.citation.supporting_text}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                ) : null}
              </section>
            )}
          </aside>

          {/* Right Centered Briefing Studio */}
          <div className="glass-panel rounded-2xl flex flex-col justify-between min-h-[560px] overflow-hidden">
            {latestSimulationScenario && simulationAiContext ? (
              <div className="border-b border-[#0B1220]/12 bg-[#F8FAFC]/90 px-6 py-3 flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge tone={latestSimulationScenario.mode === 'hypothetical_collision' ? 'amber' : 'emerald'}>
                    {latestSimulationScenario.mode === 'hypothetical_collision'
                      ? 'Mode B: Hypothetical Impact'
                      : 'Mode A: Genuine Close Approach'}
                  </Badge>
                  <span className="font-semibold text-[#0B1220]">
                    {latestSimulationScenario.primary_object.object_name} vs {latestSimulationScenario.secondary_object.object_name}
                  </span>
                  <span className="text-[#475569]">
                    Miss: {(latestSimulationScenario.source.original_miss_distance_km * 1000).toFixed(1)} m ·{' '}
                    {latestSimulationScenario.source.original_risk_classification ?? 'Unclassified'} ({latestSimulationScenario.source.scientific_confidence ?? 'N/A'}) ·{' '}
                    {latestSimulationScenario.source.source_type === 'archived_demo' ? 'Archived Demo' : 'Live Screening'}
                  </span>
                  {latestSimulationAvoidance ? (
                    <Badge tone={simulationAiContext.avoidanceStale ? 'amber' : 'neutral'}>
                      {simulationAiContext.avoidanceStale
                        ? 'Avoidance stale — recalculate in Simulation Lab'
                        : `Avoidance: ${latestSimulationAvoidance.adjusted_miss_distance_km.toFixed(3)} km`}
                    </Badge>
                  ) : null}
                </div>
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() => {
                    setSimulationAiContext(null);
                    setLatestSimulationAiResponse(null);
                  }}
                >
                  Clear simulation context
                </Button>
              </div>
            ) : null}
            <div className="flex-1 divide-y divide-[#0B1220]/12 mx-auto w-full max-w-4xl" role="log" aria-label="Flight Director conversation">
              {flightDirectorTurns.length === 0 ? (
                <div className="flex h-full min-h-[420px] flex-col items-center justify-center px-6 md:px-10 py-12 space-y-8">
                  <div className="max-w-xl text-center space-y-3">
                    <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl border border-[#0B1220]/16 bg-[#FFFFFF] text-[#0B1220]">
                      <Bot className="h-5 w-5" aria-hidden="true" />
                    </div>
                    <h2 className="font-display text-2xl font-semibold text-[#0B1220]">Ready for mission briefing</h2>
                    <p className="text-base leading-relaxed text-[#3B4558]">
                      Every query first resolves server-computed SGP4 kinematics and screening facts, then attaches handbook excerpts and optional AI narrative commentary.
                    </p>
                  </div>

                  <div className="grid w-full max-w-2xl grid-cols-1 md:grid-cols-3 gap-3.5">
                    {(latestSimulationScenario && simulationAiContext ? SIMULATION_QUICK_PROMPTS : QUICK_PROMPTS).map((prompt, idx) => {
                      const labels =
                        latestSimulationScenario && simulationAiContext
                          ? ['Explain encounter', 'Analyze avoidance', 'Simulation limits']
                          : ['Orbital state', 'Conjunction risk', 'NASA standards'];
                      return (
                        <button
                          key={prompt}
                          type="button"
                          onClick={() => handleSubmit(prompt)}
                          className="min-h-12 rounded-xl border border-[#0B1220]/16 bg-[#FFFFFF]/90 p-4 text-left hover:border-[#0B1220]/50 hover:bg-[#FFFFFF] transition-colors cursor-pointer space-y-2"
                        >
                          <div className="text-sm font-semibold text-[#0B1220]">
                            {labels[idx] ?? 'Operational inquiry'}
                          </div>
                          <p className="text-base leading-relaxed text-[#3B4558]">{prompt}</p>
                        </button>
                      );
                    })}
                  </div>
                </div>
              ) : (
                flightDirectorTurns.map((turn) => (
                  <motion.article
                    key={turn.id}
                    initial={prefersReduced ? false : { opacity: 0, y: 6 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.22, ease: MOTION_EASE }}
                    className="px-6 md:px-8 py-6 space-y-4"
                  >
                    <div className="flex items-baseline justify-between gap-4 border-b border-[#0B1220]/12 pb-3">
                      <h3 className="font-display text-lg font-semibold text-[#0B1220]">{turn.query}</h3>
                      <span className="shrink-0 text-sm text-[#3B4558] tabular-nums">
                        {formatUtcTimestamp(turn.timestampUtc)}
                      </span>
                    </div>

                    {turn.error ? (
                      <div className="flex items-start gap-2 border-l-2 border-l-[#C81E4B] bg-[#FFF1F4] p-3.5 text-base text-[#C81E4B] rounded-r-lg">
                        <AlertTriangle className="h-4 w-4 shrink-0 mt-1" aria-hidden="true" />
                        <span>{turn.error}</span>
                      </div>
                    ) : turn.response ? (
                      <div className="space-y-4 text-base">
                        <div className="flex flex-wrap items-center gap-2">
                          <Badge tone="neutral">{turn.response.resolved_intent}</Badge>
                          <Badge tone={turn.response.outcome_status.startsWith('succeeded') ? 'mint' : 'amber'}>
                            {turn.response.outcome_status}
                          </Badge>
                          <Badge tone="neutral">Physics: {turn.response.physics_completeness}</Badge>
                          <Badge tone="neutral">Evidence: {turn.response.evidence_sufficiency}</Badge>
                          <Badge tone="neutral">{turn.response.validation_status}</Badge>
                          {turn.response.is_abstention ? <Badge tone="rose">Abstention</Badge> : null}
                        </div>

                        {/* Tier A: Server Authoritative Physics */}
                        <div className="border-l-2 border-l-[#0B1220] bg-[#FFFFFF]/90 px-4 py-3.5 space-y-1.5 rounded-r-lg">
                          <div className="text-sm font-semibold text-[#0B1220]">
                            Authoritative server physics answer
                          </div>
                          <SafeMarkdown content={turn.response.direct_answer} className="text-[#0B1220]" />
                        </div>

                        {turn.response.authoritative_facts.length > 0 ? (
                          <div className="space-y-2">
                            <div className="text-sm font-semibold text-[#3B4558]">
                              Authoritative facts ({turn.response.authoritative_facts.length})
                            </div>
                            <dl className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 divide-x divide-y divide-[#0B1220]/12 border border-[#0B1220]/16 rounded-xl overflow-hidden bg-[#FFFFFF]/80">
                              {turn.response.authoritative_facts.map((fact) => (
                                <div key={fact.fact_id} className="px-3.5 py-2.5">
                                  <dt className="text-sm text-[#3B4558] truncate">
                                    {fact.fact_id}: {fact.label}
                                  </dt>
                                  <dd className="mt-0.5 text-base font-semibold text-[#0B1220] tabular-nums">
                                    {fact.value} {fact.unit ?? ''}
                                  </dd>
                                </div>
                              ))}
                            </dl>
                          </div>
                        ) : null}

                        {/* Tier B: Optional LLM Narrative */}
                        {turn.response.ai_interpretation ? (
                          <div className="border-l-2 border-l-[#2F4BC0] bg-[#EEF2FF]/75 px-4 py-3.5 space-y-1.5 rounded-r-lg">
                            <div className="text-sm font-semibold text-[#2F4BC0]">
                              Optional AI interpretation (verify against authoritative physics above)
                            </div>
                            <div className="font-medium text-[#0B1220]">
                              <SafeMarkdown content={turn.response.ai_interpretation.summary} />
                            </div>
                            {turn.response.ai_interpretation.explanation.trim() !==
                            turn.response.ai_interpretation.summary.trim() ? (
                              <SafeMarkdown
                                content={turn.response.ai_interpretation.explanation}
                                className="text-[#3B4558]"
                              />
                            ) : null}
                          </div>
                        ) : (
                          <div className="border-l-2 border-l-[#0B1220]/25 pl-3.5 py-1 text-sm text-[#3B4558]">
                            AI narration skipped or unavailable. Answer reflects server physics computations only.
                          </div>
                        )}

                        {turn.response.resolved_citations.length > 0 ? (
                          <details className="border-t border-[#0B1220]/12 pt-3">
                            <summary className="inline-flex min-h-12 items-center gap-1.5 cursor-pointer text-base font-semibold text-[#3B4558] hover:text-[#0B1220]">
                              <BookOpen className="h-4 w-4 text-[#0B1220]" aria-hidden="true" />
                              <span>NASA handbook references ({turn.response.resolved_citations.length})</span>
                            </summary>
                            <ul className="mt-2 divide-y divide-[#0B1220]/12 border-t border-[#0B1220]/12">
                              {turn.response.resolved_citations.map((cit) => (
                                <li key={cit.citation_id} className="py-2.5 text-base space-y-1">
                                  <div className="flex flex-wrap items-center justify-between gap-2">
                                    <span className="font-semibold text-[#0B1220]">
                                      {cit.doc_title} {cit.page_start ? `(p. ${cit.page_start})` : ''}
                                    </span>
                                    {cit.official_url ? (
                                      <a
                                        href={cit.official_url}
                                        target="_blank"
                                        rel="noreferrer"
                                        className="inline-flex min-h-12 items-center gap-1 text-[#2F4BC0] underline underline-offset-4 hover:text-[#0B1220]"
                                      >
                                        <span>Source</span>
                                        <ExternalLink className="h-4 w-4" aria-hidden="true" />
                                      </a>
                                    ) : null}
                                  </div>
                                  <p className="text-[#3B4558] leading-relaxed">{cit.supporting_text}</p>
                                </li>
                              ))}
                            </ul>
                          </details>
                        ) : null}

                        {turn.response.suggested_next_steps.length > 0 ? (
                          <div className="flex flex-wrap items-center gap-2 pt-1">
                            <span className="text-sm text-[#3B4558]">Follow-ups:</span>
                            {turn.response.suggested_next_steps.slice(0, 3).map((step) => (
                              <Button
                                key={step}
                                variant="default"
                                onClick={() => handleSubmit(step)}
                                className="whitespace-normal text-left h-auto py-2"
                              >
                                {step}
                              </Button>
                            ))}
                          </div>
                        ) : null}
                      </div>
                    ) : null}
                  </motion.article>
                ))
              )}

              {/* Real progress state while waiting for server physics, RAG & AI answer */}
              {isSending ? (
                <div
                  role="status"
                  aria-live="polite"
                  className="px-6 md:px-8 py-5 flex items-center gap-3 text-base text-[#0B1220]"
                >
                  <span
                    className={cn(
                      'h-2.5 w-2.5 rounded-full bg-[#0B1220]',
                      !prefersReduced && 'animate-pulse',
                    )}
                    aria-hidden="true"
                  />
                  <span>
                    {progressStage === 'session'
                      ? 'Initializing operations session...'
                      : progressStage === 'conflict'
                        ? 'Reconciling HTTP 409 context version...'
                        : includeRag && allowLlm
                          ? 'Resolving server physics facts, NASA handbook citations, and grounded commentary...'
                          : 'Computing authoritative server physics answer...'}
                  </span>
                </div>
              ) : null}
            </div>

            <div className="sticky bottom-0 border-t border-[#0B1220]/12 bg-[#FFFFFF]/95 backdrop-blur-md px-6 md:px-8 py-4 space-y-2">
              {errorMsg ? (
                <div role="status" className="text-sm font-medium text-[#C81E4B]">
                  {errorMsg}
                </div>
              ) : null}

              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  void handleSubmit();
                }}
                className="mx-auto flex w-full max-w-4xl items-center gap-3"
              >
                <label htmlFor="ai-query-input" className="visually-hidden">
                  Ask Flight Director
                </label>
                <Input
                  id="ai-query-input"
                  value={queryInput}
                  onChange={(e) => setQueryInput(e.target.value)}
                  placeholder="Ask about selected spacecraft telemetry, close-approach geometry, or NASA standards..."
                  disabled={isSending}
                />
                <Button type="submit" variant="primary" size="md" disabled={isSending || !queryInput.trim()}>
                  <Send className="h-4 w-4" aria-hidden="true" />
                  <span>{isSending ? 'Working...' : 'Send'}</span>
                </Button>
              </form>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
