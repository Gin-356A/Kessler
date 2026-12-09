import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  Camera,
  ChevronLeft,
  ChevronRight,
  Compass,
  Crosshair,
  Orbit,
  Pause,
  Play,
  RotateCcw,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import {
  clearSimulationAvoidance,
  computeSimulationAvoidance,
  createArchivedDemoSimulation,
  createSimulationFromConjunction,
  deleteSimulationScenario,
  fetchSimulationCapabilities,
  fetchSimulationContextSnapshot,
  fetchSimulationTrajectory,
} from '@/api/endpoints';
import { KesslerApiError } from '@/api/client';
import {
  Encounter3DViewport,
  type AvoidanceOverlayTrajectory,
} from '@/components/simulation/Encounter3DViewport';
import { Badge, Button, MetricReadout } from '@/components/ui/primitives';
import { formatUtcTimestamp } from '@/lib/coordinates';
import {
  DEFAULT_REPRESENTATIVE_FRAGMENTS,
  MAX_REPRESENTATIVE_FRAGMENTS,
  generateRepresentativeFragments,
  summarizeFragmentDispersion,
} from '@/lib/fragmentation';
import {
  PLAYBACK_SPEEDS,
  type EncounterCameraMode,
  type InterpolatedEncounterState,
  type SimulationPlaybackSpeed,
  formatDistanceAuto,
  formatRelativeTcaTime,
  interpolateTrajectoryAtTime,
} from '@/lib/simulationPlayback';
import { useMissionControl } from '@/state/missionControlContext';
import type {
  SimulationAvoidanceResponse,
  SimulationCapabilitiesResponse,
  SimulationFrame,
  SimulationMode,
  SimulationObjectRole,
  SimulationScenarioMetadata,
  SimulationTrajectoryResponse,
} from '@/types/api';

function Surface({
  className = '',
  children,
}: {
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <div
      className={`rounded-2xl border border-[#0B1220]/10 bg-white/90 shadow-sm backdrop-blur ${className}`}
    >
      {children}
    </div>
  );
}

function SectionHeader({ title, subtitle }: { title: string; subtitle?: string }) {
  return (
    <div className="space-y-0.5">
      <h2 className="text-sm font-semibold text-[#0B1220]">{title}</h2>
      {subtitle ? <p className="text-xs text-[#475569]">{subtitle}</p> : null}
    </div>
  );
}

function InlineNotice({
  tone,
  title,
  children,
}: {
  tone: 'warning' | 'danger';
  title: string;
  children: React.ReactNode;
}) {
  const styles =
    tone === 'warning'
      ? 'border-[#D97706]/30 bg-[#FFFBEB] text-[#92400E]'
      : 'border-[#DC2626]/30 bg-[#FEF2F2] text-[#991B1B]';
  return (
    <div className={`rounded-xl border px-4 py-3 text-xs ${styles}`}>
      <div className="font-semibold">{title}</div>
      <div className="mt-0.5">{children}</div>
    </div>
  );
}

function MetricTile({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="rounded-xl border border-[#0B1220]/10 bg-[#F8FAFC] p-3">
      <MetricReadout label={label} value={value} />
    </div>
  );
}

function formatError(err: unknown): { message: string; expired: boolean } {
  if (err instanceof KesslerApiError) {
    return {
      message: err.message,
      expired: err.status === 410,
    };
  }
  if (err instanceof Error) {
    return { message: err.message, expired: false };
  }
  return { message: 'Simulation request failed.', expired: false };
}

export function SimulationLabView() {
  const {
    setActiveTab,
    simulationSourceContext,
    latestSimulationScenario,
    setLatestSimulationScenario,
    setLatestSimulationAvoidance,
    setSimulationAiContext,
    setLatestSimulationAiResponse,
  } = useMissionControl();

  const [capabilities, setCapabilities] = useState<SimulationCapabilitiesResponse | null>(null);
  const [mode, setMode] = useState<SimulationMode>(
    () => latestSimulationScenario?.mode ?? 'predicted_close_approach',
  );
  const [frame, setFrame] = useState<SimulationFrame>('encounter_local');
  const [windowBeforeSeconds, setWindowBeforeSeconds] = useState<number>(
    () => latestSimulationScenario?.window_before_seconds ?? 120,
  );
  const [windowAfterSeconds, setWindowAfterSeconds] = useState<number>(
    () => latestSimulationScenario?.window_after_seconds ?? 120,
  );
  const [stepSeconds, setStepSeconds] = useState<number>(
    () => latestSimulationScenario?.step_seconds ?? 1,
  );

  const [scenario, setScenario] = useState<SimulationScenarioMetadata | null>(latestSimulationScenario);
  const [trajectory, setTrajectory] = useState<SimulationTrajectoryResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [errorState, setErrorState] = useState<{ message: string; expired: boolean } | null>(null);

  // Step 8: Playback & camera state
  const tRelRef = useRef<number>(0);
  const [tRelUi, setTRelUi] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [playbackSpeed, setPlaybackSpeed] = useState<SimulationPlaybackSpeed>(1);
  const [cameraMode, setCameraMode] = useState<EncounterCameraMode>('overview');
  const [cameraResetTrigger, setCameraResetTrigger] = useState<number>(0);
  const [visualScaleMultiplier, setVisualScaleMultiplier] = useState<number>(4);
  const [liveState, setLiveState] = useState<InterpolatedEncounterState | null>(null);
  const [liveAdjustedSepKm, setLiveAdjustedSepKm] = useState<number | null>(null);

  // Step 9: Representative fragmentation state (Mode B only)
  const [fragmentCount, setFragmentCount] = useState<number>(DEFAULT_REPRESENTATIVE_FRAGMENTS);
  const [showFragments, setShowFragments] = useState<boolean>(true);

  // Step 10: Collision avoidance state (Mode A only)
  const [showOriginalTrajectories, setShowOriginalTrajectories] = useState<boolean>(true);
  const [showAdjustedTrajectory, setShowAdjustedTrajectory] = useState<boolean>(true);
  const [avoidanceTargetRole, setAvoidanceTargetRole] = useState<SimulationObjectRole>('primary');
  const [avoidanceLeadTimeSeconds, setAvoidanceLeadTimeSeconds] = useState<number>(1800);
  const [alongTrackMs, setAlongTrackMs] = useState<number>(1.0);
  const [radialMs, setRadialMs] = useState<number>(0.0);
  const [crossTrackMs, setCrossTrackMs] = useState<number>(0.0);
  const [avoidanceLoading, setAvoidanceLoading] = useState<boolean>(false);
  const [avoidanceResult, setAvoidanceResult] = useState<SimulationAvoidanceResponse | null>(null);
  const [lastAvoidanceParamsKey, setLastAvoidanceParamsKey] = useState<string | null>(null);

  const currentAvoidanceParamsKey = `${avoidanceTargetRole}:${avoidanceLeadTimeSeconds}:${alongTrackMs}:${radialMs}:${crossTrackMs}`;
  const isAvoidanceStale = Boolean(
    avoidanceResult && lastAvoidanceParamsKey !== null && lastAvoidanceParamsKey !== currentAvoidanceParamsKey,
  );

  const requestSeqRef = useRef<number>(0);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchSimulationCapabilities(controller.signal)
      .then((caps) => {
        setCapabilities(caps);
        if (!latestSimulationScenario) {
          setWindowBeforeSeconds(caps.default_window_before_seconds);
          setWindowAfterSeconds(caps.default_window_after_seconds);
          setStepSeconds(caps.default_step_seconds);
        }
      })
      .catch(() => {
        // Non-blocking: defaults remain valid
      });
    return () => controller.abort();
  }, [latestSimulationScenario]);

  // Rehydrate trajectory when returning to Simulation Lab with an active scenario in context
  useEffect(() => {
    if (!scenario || trajectory) return;
    const controller = new AbortController();
    setLoading(true);
    fetchSimulationTrajectory(scenario.scenario_id, frame, controller.signal)
      .then((traj) => {
        setTrajectory(traj);
        const startT = -scenario.window_before_seconds;
        tRelRef.current = startT;
        setTRelUi(startT);
        setLiveState(interpolateTrajectoryAtTime(traj.samples, startT, traj.tca_utc));
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setScenario(null);
        setLatestSimulationScenario(null);
        setErrorState(formatError(err));
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      });
    return () => controller.abort();
  }, [frame, scenario, setLatestSimulationScenario, trajectory]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  // Deterministic playback clock advancing tRelRef.current
  useEffect(() => {
    if (!isPlaying || !trajectory) return;
    const minT = -(scenario?.window_before_seconds ?? 120);
    const maxT = scenario?.window_after_seconds ?? 120;
    let lastNow = performance.now();
    let rafId = 0;

    const stepClock = (now: number) => {
      const dtSec = Math.min(0.1, Math.max(0, (now - lastNow) / 1000));
      lastNow = now;
      const next = Math.min(maxT, Math.max(minT, tRelRef.current + dtSec * playbackSpeed));
      tRelRef.current = next;
      setTRelUi(next);
      if (next >= maxT) {
        setIsPlaying(false);
        return;
      }
      rafId = window.requestAnimationFrame(stepClock);
    };

    rafId = window.requestAnimationFrame(stepClock);
    return () => window.cancelAnimationFrame(rafId);
  }, [isPlaying, playbackSpeed, scenario, trajectory]);

  const seekToTime = useCallback(
    (nextTRel: number) => {
      const minT = -(scenario?.window_before_seconds ?? 120);
      const maxT = scenario?.window_after_seconds ?? 120;
      const clamped = Math.min(maxT, Math.max(minT, nextTRel));
      tRelRef.current = clamped;
      setTRelUi(clamped);
      if (trajectory) {
        setLiveState(interpolateTrajectoryAtTime(trajectory.samples, clamped, trajectory.tca_utc));
      }
    },
    [scenario?.window_after_seconds, scenario?.window_before_seconds, trajectory],
  );

  const runScenarioGeneration = useCallback(
    async (kind: 'conjunction' | 'archived_demo', overrideMode?: SimulationMode) => {
      const effectiveMode = overrideMode ?? mode;
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      const seq = ++requestSeqRef.current;

      setIsPlaying(false);
      setLoading(true);
      setErrorState(null);
      setAvoidanceResult(null);
      setLastAvoidanceParamsKey(null);
      setLiveAdjustedSepKm(null);
      setLatestSimulationAvoidance(null);
      setLatestSimulationAiResponse(null);

      try {
        let created: SimulationScenarioMetadata;
        if (kind === 'conjunction') {
          const eventId = simulationSourceContext?.eventId ?? scenario?.source.event_id;
          const datasetId = simulationSourceContext?.datasetId ?? scenario?.source.dataset_id ?? null;
          const jobId = simulationSourceContext?.jobId ?? scenario?.source.job_id ?? null;
          if (!eventId) {
            throw new Error('Select a conjunction from the Conjunctions tab or load the Archived Demo.');
          }
          created = await createSimulationFromConjunction(
            {
              event_id: eventId,
              dataset_id: datasetId,
              job_id: jobId,
              mode: effectiveMode,
              window_before_seconds: windowBeforeSeconds,
              window_after_seconds: windowAfterSeconds,
              step_seconds: stepSeconds,
            },
            controller.signal,
          );
        } else {
          created = await createArchivedDemoSimulation(
            {
              mode: effectiveMode,
              window_before_seconds: windowBeforeSeconds,
              window_after_seconds: windowAfterSeconds,
              step_seconds: stepSeconds,
            },
            controller.signal,
          );
        }

        const traj = await fetchSimulationTrajectory(created.scenario_id, frame, controller.signal);
        if (seq !== requestSeqRef.current) return;

        setScenario(created);
        setLatestSimulationScenario(created);
        setTrajectory(traj);
        setSimulationAiContext({
          scenarioId: created.scenario_id,
          scenarioVersion: created.scenario_id,
          avoidanceVersion: 'none',
          avoidanceStale: false,
        });

        if (created.step10_avoidance.recommended_maneuver_role) {
          setAvoidanceTargetRole(created.step10_avoidance.recommended_maneuver_role);
        }

        const startT = -created.window_before_seconds;
        tRelRef.current = startT;
        setTRelUi(startT);
        setLiveState(interpolateTrajectoryAtTime(traj.samples, startT, traj.tca_utc));
      } catch (err) {
        if (controller.signal.aborted || seq !== requestSeqRef.current) return;
        setErrorState(formatError(err));
      } finally {
        if (seq === requestSeqRef.current) {
          setLoading(false);
        }
      }
    },
    [
      frame,
      mode,
      scenario?.source.dataset_id,
      scenario?.source.event_id,
      scenario?.source.job_id,
      setLatestSimulationScenario,
      simulationSourceContext,
      stepSeconds,
      windowAfterSeconds,
      windowBeforeSeconds,
    ],
  );

  const handleModeSwitch = useCallback(
    (nextMode: SimulationMode) => {
      setMode(nextMode);
      setIsPlaying(false);
      setAvoidanceResult(null);
      setLastAvoidanceParamsKey(null);
      setLiveAdjustedSepKm(null);
      setLatestSimulationAvoidance(null);
      setLatestSimulationAiResponse(null);
      if (scenario && scenario.mode !== nextMode) {
        const kind =
          scenario.source.source_type === 'archived_demo' ? 'archived_demo' : 'conjunction';
        void runScenarioGeneration(kind, nextMode);
      }
    },
    [runScenarioGeneration, scenario],
  );

  const handleReset = useCallback(async () => {
    abortRef.current?.abort();
    const seq = ++requestSeqRef.current;
    const currentId = scenario?.scenario_id;
    setIsPlaying(false);
    setScenario(null);
    setTrajectory(null);
    setLiveState(null);
    setLiveAdjustedSepKm(null);
    setAvoidanceResult(null);
    setLatestSimulationScenario(null);
    setLatestSimulationAvoidance(null);
    setSimulationAiContext(null);
    setLatestSimulationAiResponse(null);
    setErrorState(null);
    setLoading(false);
    tRelRef.current = 0;
    setTRelUi(0);

    if (currentId) {
      try {
        await deleteSimulationScenario(currentId);
      } catch {
        // Ignore cleanup errors for expired/missing scenarios
      }
    }
    if (seq !== requestSeqRef.current) return;
  }, [scenario?.scenario_id, setLatestSimulationScenario]);

  const handleComputeAvoidance = useCallback(async () => {
    if (!scenario) return;
    setAvoidanceLoading(true);
    setErrorState(null);
    try {
      const res = await computeSimulationAvoidance(scenario.scenario_id, {
        target_role: avoidanceTargetRole,
        lead_time_seconds: avoidanceLeadTimeSeconds,
        radial_m_s: radialMs,
        along_track_m_s: alongTrackMs,
        cross_track_m_s: crossTrackMs,
      });
      setAvoidanceResult(res);
      setLatestSimulationAvoidance(res);
      setLatestSimulationAiResponse(null);
      setLastAvoidanceParamsKey(currentAvoidanceParamsKey);
      setShowAdjustedTrajectory(true);
    } catch (err) {
      setErrorState(formatError(err));
    } finally {
      setAvoidanceLoading(false);
    }
  }, [
    alongTrackMs,
    avoidanceLeadTimeSeconds,
    avoidanceTargetRole,
    crossTrackMs,
    currentAvoidanceParamsKey,
    radialMs,
    scenario,
  ]);

  const handleClearAvoidance = useCallback(async () => {
    if (!scenario) return;
    setAvoidanceResult(null);
    setLatestSimulationAvoidance(null);
    setLatestSimulationAiResponse(null);
    try {
      await clearSimulationAvoidance(scenario.scenario_id);
    } catch {
      // Ignore cleanup errors
    }
  }, [scenario, setLatestSimulationAiResponse, setLatestSimulationAvoidance]);

  const handleAnalyzeWithFlightDirector = useCallback(async () => {
    if (!scenario) return;
    setIsPlaying(false);
    try {
      const snap = await fetchSimulationContextSnapshot(scenario.scenario_id);
      setSimulationAiContext({
        scenarioId: snap.scenario_id,
        scenarioVersion: snap.scenario_version,
        avoidanceVersion: snap.avoidance_version,
        avoidanceStale: isAvoidanceStale,
      });
    } catch {
      setSimulationAiContext({
        scenarioId: scenario.scenario_id,
        scenarioVersion: scenario.scenario_id,
        avoidanceVersion: 'none',
        avoidanceStale: isAvoidanceStale,
      });
    }
    setActiveTab('flight-director');
  }, [isAvoidanceStale, scenario, setActiveTab, setSimulationAiContext]);

  // Step 9 deterministic seeded fragments (computed only in Mode B)
  const fragments = useMemo(() => {
    if (!scenario || scenario.mode !== 'hypothetical_collision') return [];
    return generateRepresentativeFragments(
      scenario.step9_impact.deterministic_seed,
      fragmentCount,
      scenario.source.original_relative_velocity_km_s,
    );
  }, [fragmentCount, scenario]);

  const dispersionSummary = useMemo(() => {
    if (!scenario || scenario.mode !== 'hypothetical_collision' || tRelUi < 0) return null;
    return summarizeFragmentDispersion(fragments, tRelUi);
  }, [fragments, scenario, tRelUi]);

  // Step 10 overlay adapter
  const avoidanceOverlay: AvoidanceOverlayTrajectory | null = useMemo(() => {
    if (!avoidanceResult) return null;
    return {
      label: `${avoidanceResult.target_object_name} Avoidance`,
      targetRole: avoidanceResult.target_role,
      samples: avoidanceResult.samples.map((s) => ({
        t_rel_tca_seconds: s.t_rel_tca_seconds,
        itrf_km: s.adjusted_itrf_km,
        local_km: s.adjusted_local_km,
        adjusted_separation_km: s.adjusted_separation_km,
      })),
      maneuverBurnTRelS: avoidanceResult.maneuver_burn_t_rel_s,
      adjustedTcaLocalKm: null,
    };
  }, [avoidanceResult]);

  const currentPlaybackState = useMemo(() => {
    if (liveState) return liveState;
    if (!trajectory) return null;
    return interpolateTrajectoryAtTime(trajectory.samples, tRelUi, trajectory.tca_utc);
  }, [liveState, tRelUi, trajectory]);

  const minWindowT = -(scenario?.window_before_seconds ?? 120);
  const maxWindowT = scenario?.window_after_seconds ?? 120;

  const hasUnappliedConfig = Boolean(
    scenario &&
      (scenario.mode !== mode ||
        scenario.window_before_seconds !== windowBeforeSeconds ||
        scenario.window_after_seconds !== windowAfterSeconds ||
        scenario.step_seconds !== stepSeconds),
  );

  return (
    <div className="mx-auto w-full max-w-[1440px] space-y-6 px-4 py-6 md:px-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-xl font-semibold tracking-tight text-[#0B1220]">
              Collision Simulation Laboratory
            </h1>
            {scenario ? (
              <Badge tone={scenario.mode === 'hypothetical_collision' ? 'amber' : 'emerald'}>
                {scenario.mode === 'hypothetical_collision'
                  ? 'Mode B: Hypothetical Collision (Counterfactual)'
                  : 'Mode A: Predicted Close Approach (Genuine)'}
              </Badge>
            ) : (
              <Badge tone="neutral">Isolated Trajectory Lab</Badge>
            )}
            {hasUnappliedConfig ? (
              <Badge tone="amber">Unapplied config changes</Badge>
            ) : null}
          </div>
          <p className="mt-1 text-sm text-[#475569]">
            3D encounter playback, counterfactual impact dispersion, and DOP853 avoidance visualization separated from genuine orbital evidence.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {scenario ? (
            <>
              <Button
                size="sm"
                variant="ink"
                disabled={loading}
                onClick={() => void handleAnalyzeWithFlightDirector()}
              >
                <Activity className="h-3.5 w-3.5" />
                Analyze with Flight Director
              </Button>
              <Button
                size="sm"
                variant="default"
                disabled={loading}
                onClick={() => {
                  setIsPlaying(false);
                  setActiveTab('reports');
                }}
              >
                Export Report
              </Button>
            </>
          ) : null}
          <Button
            size="sm"
            variant="default"
            onClick={() => {
              setIsPlaying(false);
              setActiveTab('conjunctions');
            }}
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Back to Conjunctions
          </Button>
        </div>
      </div>

      {errorState ? (
        <InlineNotice
          tone={errorState.expired ? 'warning' : 'danger'}
          title={errorState.expired ? 'Simulation scenario expired' : 'Simulation error'}
        >
          {errorState.message}
        </InlineNotice>
      ) : null}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left Column: Source, Mode, Avoidance / Fragment Controls */}
        <div className="space-y-5 lg:col-span-4">
          <Surface className="p-5 space-y-4">
            <SectionHeader
              title="1. Encounter Source"
              subtitle="Import a trusted conjunction or load the portable archived demo."
            />

            {scenario ? (
              <div className="rounded-xl border border-[#0B1220]/10 bg-[#F8FAFC] p-3.5 text-xs space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-[#0B1220]">
                    {scenario.primary_object.object_name} vs {scenario.secondary_object.object_name}
                  </span>
                  <Badge tone="neutral">
                    {scenario.source.source_type === 'archived_demo' ? 'Archived Demo' : 'Imported Screening'}
                  </Badge>
                </div>
                <div className="text-[#475569]">
                  NORAD {scenario.primary_object.norad_cat_id} / {scenario.secondary_object.norad_cat_id} · Dataset:{' '}
                  {scenario.source.dataset_id ?? 'N/A'}
                </div>
                <div className="text-[#475569]">
                  Ref: {formatUtcTimestamp(scenario.source.evaluation_reference_time_utc)} · TCA:{' '}
                  {formatUtcTimestamp(scenario.source.original_tca_utc)}
                </div>
                <div className="text-[#475569]">
                  Completeness: {scenario.source.screening_completeness} · Confidence:{' '}
                  {scenario.source.scientific_confidence ?? 'N/A'} · Risk:{' '}
                  {scenario.source.original_risk_classification ?? 'Unclassified'}
                </div>
              </div>
            ) : simulationSourceContext ? (
              <div className="rounded-xl border border-[#0B1220]/10 bg-[#F8FAFC] p-3.5 text-xs space-y-1">
                <div className="font-semibold text-[#0B1220]">
                  Selected Input: {simulationSourceContext.primaryName} vs {simulationSourceContext.secondaryName}
                </div>
                <div className="text-[#475569]">
                  NORAD {simulationSourceContext.primaryNoradId} / {simulationSourceContext.secondaryNoradId}
                </div>
                <div className="text-[#475569]">
                  TCA: {formatUtcTimestamp(simulationSourceContext.tcaUtc)} · Miss:{' '}
                  {formatDistanceAuto(simulationSourceContext.minimumSeparationKm)}
                </div>
              </div>
            ) : (
              <div className="rounded-xl border border-dashed border-[#0B1220]/15 p-3.5 text-xs text-[#64748B]">
                No conjunction selected from ConjunctionsView. Load the Archived Demo below or select an event in Conjunctions.
              </div>
            )}

            <div className="flex flex-wrap gap-2">
              <Button
                size="sm"
                variant="ink"
                disabled={loading || !simulationSourceContext}
                onClick={() => void runScenarioGeneration('conjunction')}
              >
                <Play className="h-3.5 w-3.5" />
                {loading ? 'Generating...' : 'Generate from Conjunction'}
              </Button>
              <Button
                size="sm"
                variant="default"
                disabled={loading || (capabilities !== null && !capabilities.archived_demo_available)}
                onClick={() => void runScenarioGeneration('archived_demo')}
              >
                <Sparkles className="h-3.5 w-3.5" />
                Load Archived Demo
              </Button>
              <Button
                size="sm"
                variant="ghost"
                disabled={loading && !scenario}
                onClick={() => void handleReset()}
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset
              </Button>
            </div>
          </Surface>

          <Surface className="p-5 space-y-4">
            <SectionHeader
              title="2. Scenario Mode & Window"
              subtitle="Mode A preserves genuine orbits; Mode B isolates counterfactual impact."
            />

            <div className="grid grid-cols-1 gap-2">
              <button
                type="button"
                disabled={loading}
                onClick={() => handleModeSwitch('predicted_close_approach')}
                className={`rounded-xl border p-3 text-left transition ${
                  mode === 'predicted_close_approach'
                    ? 'border-[#0B1220] bg-[#0B1220]/5'
                    : 'border-[#0B1220]/12 hover:bg-[#0B1220]/[0.02]'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-[#0B1220]">
                    Mode A — Predicted Close Approach
                  </span>
                  <Badge tone="emerald">Genuine</Badge>
                </div>
                <p className="mt-1 text-[11px] text-[#475569]">
                  Unmodified SGP4 trajectories preserving predicted TCA and miss distance.
                </p>
              </button>

              <button
                type="button"
                disabled={loading}
                onClick={() => handleModeSwitch('hypothetical_collision')}
                className={`rounded-xl border p-3 text-left transition ${
                  mode === 'hypothetical_collision'
                    ? 'border-[#B45309] bg-[#FEF3C7]/40'
                    : 'border-[#0B1220]/12 hover:bg-[#0B1220]/[0.02]'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-[#0B1220]">
                    Mode B — Hypothetical Collision
                  </span>
                  <Badge tone="amber">Counterfactual</Badge>
                </div>
                <p className="mt-1 text-[11px] text-[#475569]">
                  Applies a documented raised-cosine kinematic displacement to secondary object at TCA.
                </p>
              </button>
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <label className="space-y-1">
                <span className="text-[#475569]">Before TCA (s)</span>
                <input
                  type="number"
                  min={1}
                  max={capabilities?.max_half_window_seconds ?? 600}
                  value={windowBeforeSeconds}
                  onChange={(e) => setWindowBeforeSeconds(Number(e.target.value) || 120)}
                  className="w-full rounded-lg border border-[#0B1220]/15 bg-white px-2.5 py-1.5 text-xs text-[#0B1220]"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[#475569]">After TCA (s)</span>
                <input
                  type="number"
                  min={1}
                  max={capabilities?.max_half_window_seconds ?? 600}
                  value={windowAfterSeconds}
                  onChange={(e) => setWindowAfterSeconds(Number(e.target.value) || 120)}
                  className="w-full rounded-lg border border-[#0B1220]/15 bg-white px-2.5 py-1.5 text-xs text-[#0B1220]"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[#475569]">Step (s)</span>
                <input
                  type="number"
                  min={capabilities?.min_step_seconds ?? 0.25}
                  max={capabilities?.max_step_seconds ?? 60}
                  step="0.25"
                  value={stepSeconds}
                  onChange={(e) => setStepSeconds(Number(e.target.value) || 1)}
                  className="w-full rounded-lg border border-[#0B1220]/15 bg-white px-2.5 py-1.5 text-xs text-[#0B1220]"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[#475569]">Reference Frame</span>
                <select
                  value={frame}
                  onChange={(e) => setFrame(e.target.value as SimulationFrame)}
                  className="w-full rounded-lg border border-[#0B1220]/15 bg-white px-2.5 py-1.5 text-xs text-[#0B1220]"
                >
                  <option value="encounter_local">ENCOUNTER_LOCAL</option>
                  <option value="gcrs">GCRS</option>
                  <option value="itrf">ITRF</option>
                </select>
              </label>
            </div>
          </Surface>

          {/* Step 9 Fragment Controls (Mode B only) */}
          {scenario && scenario.mode === 'hypothetical_collision' ? (
            <Surface className="border-[#D97706]/35 bg-[#FFFBEB]/60 p-5 space-y-3">
              <SectionHeader
                title="3. Representative Debris Cloud"
                subtitle="Illustrative seeded linear dispersion; complete fragmentation is a counterfactual scenario assumption, not a verified physical outcome."
              />
              <div className="flex items-center justify-between text-xs">
                <label className="flex items-center gap-2 text-[#78350F]">
                  <input
                    type="checkbox"
                    checked={showFragments}
                    onChange={(e) => setShowFragments(e.target.checked)}
                  />
                  Show representative fragments
                </label>
                <span className="font-mono text-[#92400E]">{fragmentCount} pts</span>
              </div>
              <input
                type="range"
                min={12}
                max={MAX_REPRESENTATIVE_FRAGMENTS}
                step={4}
                value={fragmentCount}
                onChange={(e) => setFragmentCount(Number(e.target.value))}
                className="w-full"
              />
              <div className="text-[11px] text-[#78350F]">
                Seed: {scenario.step9_impact.deterministic_seed} · Seek before TCA to restore pre-impact state.
              </div>
            </Surface>
          ) : null}

          {/* Step 10 Avoidance Controls (Mode A only) */}
          {scenario && scenario.mode === 'predicted_close_approach' ? (
            <Surface className="p-5 space-y-3">
              <SectionHeader
                title="3. Collision Avoidance"
                subtitle="DOP853 + J2 differential maneuver on genuine Mode A evidence."
              />
              {scenario.step10_avoidance.maneuverable_roles.length === 0 ? (
                <InlineNotice tone="warning" title="Passive debris pair">
                  Neither object is an active spacecraft; debris cannot execute avoidance burns.
                </InlineNotice>
              ) : (
                <>
                  <div className="grid grid-cols-2 gap-2.5 text-xs">
                    <label className="space-y-1">
                      <span className="text-[#475569]">Maneuvering Object</span>
                      <select
                        value={avoidanceTargetRole}
                        onChange={(e) =>
                          setAvoidanceTargetRole(e.target.value as SimulationObjectRole)
                        }
                        className="w-full rounded-lg border border-[#0B1220]/15 bg-white px-2 py-1.5 text-xs"
                      >
                        {scenario.step10_avoidance.maneuverable_roles.map((r) => (
                          <option key={r} value={r}>
                            {r === 'primary'
                              ? `${scenario.primary_object.object_name} (Primary)`
                              : `${scenario.secondary_object.object_name} (Secondary)`}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="space-y-1">
                      <span className="text-[#475569]">Lead Time (s)</span>
                      <input
                        type="number"
                        min={60}
                        max={14400}
                        step={60}
                        value={avoidanceLeadTimeSeconds}
                        onChange={(e) =>
                          setAvoidanceLeadTimeSeconds(Number(e.target.value) || 1800)
                        }
                        className="w-full rounded-lg border border-[#0B1220]/15 bg-white px-2 py-1.5 text-xs"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-[#475569]">Along-track (m/s)</span>
                      <input
                        type="number"
                        min={-50}
                        max={50}
                        step={0.1}
                        value={alongTrackMs}
                        onChange={(e) => setAlongTrackMs(Number(e.target.value))}
                        className="w-full rounded-lg border border-[#0B1220]/15 bg-white px-2 py-1.5 text-xs"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-[#475569]">Radial (m/s)</span>
                      <input
                        type="number"
                        min={-50}
                        max={50}
                        step={0.1}
                        value={radialMs}
                        onChange={(e) => setRadialMs(Number(e.target.value))}
                        className="w-full rounded-lg border border-[#0B1220]/15 bg-white px-2 py-1.5 text-xs"
                      />
                    </label>
                    <label className="space-y-1 col-span-2">
                      <span className="text-[#475569]">Cross-track (m/s)</span>
                      <input
                        type="number"
                        min={-50}
                        max={50}
                        step={0.1}
                        value={crossTrackMs}
                        onChange={(e) => setCrossTrackMs(Number(e.target.value))}
                        className="w-full rounded-lg border border-[#0B1220]/15 bg-white px-2 py-1.5 text-xs"
                      />
                    </label>
                  </div>

                  <div className="flex flex-wrap gap-2">
                    <Button
                      size="sm"
                      variant="ink"
                      disabled={avoidanceLoading}
                      onClick={() => void handleComputeAvoidance()}
                    >
                      <Orbit className="h-3.5 w-3.5" />
                      {avoidanceLoading ? 'Simulating Burn...' : 'Simulate Avoidance'}
                    </Button>
                    {avoidanceResult ? (
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={() => void handleClearAvoidance()}
                      >
                        Clear Avoidance
                      </Button>
                    ) : null}
                  </div>
                </>
              )}
            </Surface>
          ) : null}
        </div>

        {/* Right Column: 3D Viewport, Timeline Playback, Live Metrics, Mode B / Step 10 Panels */}
        <div className="space-y-5 lg:col-span-8">
          {!scenario || !trajectory ? (
            <Surface className="flex min-h-[380px] flex-col items-center justify-center p-8 text-center">
              <Compass className="h-8 w-8 text-[#64748B]" />
              <h2 className="mt-3 text-base font-semibold text-[#0B1220]">
                No simulation scenario generated yet
              </h2>
              <p className="mt-1 max-w-md text-xs text-[#475569]">
                Select Mode A or Mode B on the left, then generate from a conjunction or load the archived December 2026 demonstration encounter.
              </p>
            </Surface>
          ) : (
            <>
              <Surface className="p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <SectionHeader
                    title="3D Encounter Viewport"
                    subtitle={`${scenario.source.source_label} · Scenario ${scenario.scenario_id}`}
                  />
                  <div className="flex flex-wrap items-center gap-1.5">
                    {(
                      [
                        ['overview', 'Overview'],
                        ['close_approach', 'Close Approach'],
                        ['track_primary', 'Track A'],
                        ['track_secondary', 'Track B'],
                        ['follow_center', 'Center'],
                        ['free_orbit', 'Free Orbit'],
                      ] as const
                    ).map(([id, label]) => (
                      <Button
                        key={id}
                        size="sm"
                        variant={cameraMode === id ? 'ink' : 'default'}
                        onClick={() => {
                          setCameraMode(id);
                          if (id === 'close_approach') {
                            setIsPlaying(false);
                            setPlaybackSpeed(0.25);
                            seekToTime(Math.max(minWindowT, -5));
                          }
                        }}
                      >
                        <Camera className="h-3 w-3" />
                        {label}
                      </Button>
                    ))}
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => {
                        setCameraMode('overview');
                        setCameraResetTrigger((c) => c + 1);
                      }}
                    >
                      Reset Camera
                    </Button>
                  </div>
                </div>

                <Encounter3DViewport
                  scenario={scenario}
                  trajectory={trajectory}
                  tRelRef={tRelRef}
                  cameraMode={cameraMode}
                  cameraResetTrigger={cameraResetTrigger}
                  visualScaleMultiplier={visualScaleMultiplier}
                  showOriginalTrajectories={showOriginalTrajectories}
                  showAdjustedTrajectory={showAdjustedTrajectory}
                  showFragments={showFragments}
                  fragments={fragments}
                  avoidanceOverlay={avoidanceOverlay}
                  onLiveStateSample={(st, adjSep) => {
                    setLiveState(st);
                    setLiveAdjustedSepKm(adjSep);
                  }}
                />

                {/* Timeline & Playback Controls (Step 8.3) */}
                <div className="space-y-3 rounded-xl border border-[#0B1220]/10 bg-[#F8FAFC] p-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <Button
                        size="sm"
                        variant="ink"
                        onClick={() => {
                          if (!isPlaying && tRelUi >= maxWindowT - 1e-3) {
                            seekToTime(minWindowT);
                          }
                          setIsPlaying((p) => !p);
                        }}
                      >
                        {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                        {isPlaying ? 'Pause' : 'Play'}
                      </Button>
                      <Button
                        size="sm"
                        variant="default"
                        onClick={() => {
                          setIsPlaying(false);
                          seekToTime(minWindowT);
                        }}
                      >
                        <RotateCcw className="h-3.5 w-3.5" />
                        Restart
                      </Button>
                      <Button
                        size="sm"
                        variant="default"
                        onClick={() => {
                          setIsPlaying(false);
                          seekToTime(tRelUi - scenario.step_seconds);
                        }}
                      >
                        <ChevronLeft className="h-3.5 w-3.5" />
                        Step -
                      </Button>
                      <Button
                        size="sm"
                        variant="default"
                        onClick={() => {
                          setIsPlaying(false);
                          seekToTime(tRelUi + scenario.step_seconds);
                        }}
                      >
                        Step +
                        <ChevronRight className="h-3.5 w-3.5" />
                      </Button>
                      <Button
                        size="sm"
                        variant="default"
                        onClick={() => {
                          setIsPlaying(false);
                          seekToTime(0);
                        }}
                      >
                        <Crosshair className="h-3.5 w-3.5" />
                        Jump to TCA
                      </Button>
                    </div>

                    <div className="flex items-center gap-2 text-xs">
                      <span className="text-[#475569]">Speed:</span>
                      <select
                        aria-label="Playback speed"
                        value={playbackSpeed}
                        onChange={(e) =>
                          setPlaybackSpeed(Number(e.target.value) as SimulationPlaybackSpeed)
                        }
                        className="rounded-lg border border-[#0B1220]/15 bg-white px-2 py-1 text-xs"
                      >
                        {PLAYBACK_SPEEDS.map((spd) => (
                          <option key={spd} value={spd}>
                            {spd}x
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <div className="space-y-1">
                    <input
                      type="range"
                      aria-label="Encounter timeline scrubber"
                      min={minWindowT}
                      max={maxWindowT}
                      step={Math.min(0.25, scenario.step_seconds)}
                      value={tRelUi}
                      onChange={(e) => {
                        setIsPlaying(false);
                        seekToTime(Number(e.target.value));
                      }}
                      className="w-full"
                    />
                    <div className="flex justify-between text-[11px] font-mono text-[#475569]">
                      <span>{minWindowT}s</span>
                      <span className="font-semibold text-[#0B1220]">
                        {formatRelativeTcaTime(tRelUi)} ·{' '}
                        {currentPlaybackState?.isInterpolated ? 'Interpolated' : 'Exact sample'}
                      </span>
                      <span>+{maxWindowT}s</span>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#0B1220]/10 pt-2 text-[11px] text-[#475569]">
                    <label className="flex items-center gap-2">
                      <span>Symbolic Model Scale: {visualScaleMultiplier}x</span>
                      <input
                        type="range"
                        min={1}
                        max={50}
                        value={visualScaleMultiplier}
                        onChange={(e) => setVisualScaleMultiplier(Number(e.target.value))}
                      />
                    </label>
                    <div className="flex items-center gap-3">
                      <label className="flex items-center gap-1.5">
                        <input
                          type="checkbox"
                          checked={showOriginalTrajectories}
                          onChange={(e) => setShowOriginalTrajectories(e.target.checked)}
                        />
                        Original paths
                      </label>
                      {avoidanceResult ? (
                        <label className="flex items-center gap-1.5">
                          <input
                            type="checkbox"
                            checked={showAdjustedTrajectory}
                            onChange={(e) => setShowAdjustedTrajectory(e.target.checked)}
                          />
                          Avoidance path
                        </label>
                      ) : null}
                    </div>
                  </div>
                </div>

                <div className="rounded-xl border border-[#0B1220]/10 bg-[#F8FAFC] p-3 text-[11px] text-[#475569]">
                  {scenario.physical_vs_display.display_scale_note} Visual model overlap does not determine physical collision.
                  {scenario.mode === 'hypothetical_collision' && tRelUi >= 0
                    ? ' Pre-impact trajectory lines are shown strictly as reference paths; intact spacecraft are hidden post-impact under the illustrative complete-fragmentation assumption.'
                    : ''}
                </div>
              </Surface>

              {/* Live Encounter Metrics (Step 8.4) */}
              <Surface className="p-5 space-y-4">
                <SectionHeader
                  title="Live Encounter Metrics"
                  subtitle="Instantaneous playback telemetry alongside preserved authoritative screening metrics."
                />
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <MetricTile
                    label="Current Separation"
                    value={
                      currentPlaybackState?.valid
                        ? formatDistanceAuto(currentPlaybackState.separationKm)
                        : 'Invalid state'
                    }
                  />
                  <MetricTile
                    label="Current Rel. Speed (GCRS)"
                    value={
                      currentPlaybackState?.relativeSpeedKmS !== null &&
                      currentPlaybackState?.relativeSpeedKmS !== undefined
                        ? `${currentPlaybackState.relativeSpeedKmS.toFixed(3)} km/s`
                        : 'N/A'
                    }
                  />
                  <MetricTile
                    label="Original Predicted Min"
                    value={formatDistanceAuto(scenario.source.original_miss_distance_km)}
                  />
                  <MetricTile
                    label="Source Confidence"
                    value={scenario.source.scientific_confidence ?? 'N/A'}
                  />
                </div>
                <div className="text-xs text-[#475569] space-y-1">
                  <div>
                    <span className="font-medium text-[#0B1220]">Current UTC:</span>{' '}
                    {formatUtcTimestamp(currentPlaybackState?.tUtcIso ?? scenario.source.original_tca_utc)}{' '}
                    ({formatRelativeTcaTime(tRelUi)})
                  </div>
                  <div>
                    <span className="font-medium text-[#0B1220]">Authoritative TCA:</span>{' '}
                    {formatUtcTimestamp(scenario.source.original_tca_utc)} · TCA Rel. Speed:{' '}
                    {scenario.source.original_relative_velocity_km_s !== null &&
                    scenario.source.original_relative_velocity_km_s !== undefined
                      ? `${scenario.source.original_relative_velocity_km_s.toFixed(3)} km/s`
                      : 'N/A'}{' '}
                    · Risk:{' '}
                    {scenario.source.original_risk_score !== null
                      ? `${scenario.source.original_risk_score.toFixed(1)}/100`
                      : 'N/A'}{' '}
                    ({scenario.source.original_risk_classification ?? 'Unclassified'})
                  </div>
                </div>
              </Surface>

              {/* Mode B Impact & Dispersion Metrics (Step 9.8) */}
              {scenario.mode === 'hypothetical_collision' && scenario.hypothetical_assumption ? (
                <Surface className="border-[#D97706]/35 bg-[#FFFBEB]/60 p-5 space-y-3">
                  <div className="flex items-center gap-2">
                    <AlertTriangle className="h-4 w-4 text-[#B45309]" />
                    <h3 className="text-sm font-semibold text-[#92400E]">
                      Counterfactual Mode B & Impact Dispersion Metrics
                    </h3>
                  </div>
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-xs">
                    <MetricTile
                      label="Hypothetical Miss"
                      value={`${scenario.hypothetical_assumption.hypothetical_miss_distance_km.toFixed(3)} km`}
                    />
                    <MetricTile
                      label="Applied Displacement"
                      value={formatDistanceAuto(
                        scenario.hypothetical_assumption.applied_displacement_magnitude_km,
                      )}
                    />
                    <MetricTile
                      label="Representative Fragments"
                      value={fragments.length}
                    />
                    <MetricTile
                      label="Post-Impact Dispersion"
                      value={
                        dispersionSummary
                          ? formatDistanceAuto(dispersionSummary.maxDispersionRadiusKm)
                          : 'Pre-impact'
                      }
                    />
                  </div>
                  {dispersionSummary ? (
                    <div className="text-xs text-[#78350F]">
                      Elapsed post-impact: +{dispersionSummary.elapsedPostImpactSeconds.toFixed(1)}s · Mean
                      dispersion speed: {dispersionSummary.meanDispersionSpeedKmS.toFixed(3)} km/s.{' '}
                      {dispersionSummary.modelNote}
                    </div>
                  ) : null}
                  <ul className="list-disc pl-5 text-xs text-[#78350F] space-y-1">
                    {scenario.hypothetical_assumption.limitations.map((lim, i) => (
                      <li key={i}>{lim}</li>
                    ))}
                  </ul>
                </Surface>
              ) : null}

              {/* Step 10 Avoidance Comparison Metrics (Mode A) */}
              {avoidanceResult ? (
                <Surface className="border-[#059669]/30 bg-[#ECFDF5]/60 p-5 space-y-3">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Activity className="h-4 w-4 text-[#059669]" />
                      <h3 className="text-sm font-semibold text-[#065F46]">
                        Before-and-After Avoidance Comparison ({avoidanceResult.target_object_name})
                      </h3>
                    </div>
                    <div className="flex items-center gap-2">
                      {isAvoidanceStale ? (
                        <Badge tone="amber">Inputs changed — click Simulate Avoidance</Badge>
                      ) : null}
                      <Badge tone="neutral">
                        Secondary: {avoidanceResult.secondary_screening_status}
                      </Badge>
                    </div>
                  </div>
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-xs">
                    <MetricTile
                      label="Original Miss"
                      value={formatDistanceAuto(avoidanceResult.original_miss_distance_km)}
                    />
                    <MetricTile
                      label="Adjusted Miss"
                      value={formatDistanceAuto(avoidanceResult.adjusted_miss_distance_km)}
                    />
                    <MetricTile
                      label="Miss Delta"
                      value={`${avoidanceResult.miss_distance_change_km >= 0 ? '+' : ''}${formatDistanceAuto(avoidanceResult.miss_distance_change_km)}`}
                    />
                    <MetricTile
                      label="Delta-v Magnitude"
                      value={`${avoidanceResult.delta_v_magnitude_m_s.toFixed(2)} m/s`}
                    />
                  </div>
                  <div className="text-xs text-[#065F46] space-y-1">
                    <div>
                      <span className="font-semibold">Burn Epoch:</span>{' '}
                      {formatUtcTimestamp(avoidanceResult.maneuver_burn_utc)} (
                      {formatRelativeTcaTime(avoidanceResult.maneuver_burn_t_rel_s)}
                      {avoidanceResult.maneuver_burn_t_rel_s < minWindowT ||
                      avoidanceResult.maneuver_burn_t_rel_s > maxWindowT
                        ? ' — outside current preview window'
                        : ''}
                      ) · <span className="font-semibold">Adjusted TCA:</span>{' '}
                      {formatUtcTimestamp(avoidanceResult.adjusted_tca_utc)} (
                      {formatRelativeTcaTime(avoidanceResult.adjusted_tca_t_rel_s)})
                      {avoidanceResult.adjusted_minimum_at_window_boundary
                        ? ' [Window boundary]'
                        : ''}
                    </div>
                    {liveAdjustedSepKm !== null ? (
                      <div>
                        <span className="font-semibold">Current Adjusted Separation (at playback):</span>{' '}
                        {formatDistanceAuto(liveAdjustedSepKm)}
                      </div>
                    ) : null}
                    <div>{avoidanceResult.secondary_screening_note}</div>
                    <div>{avoidanceResult.maneuver_authority_note}</div>
                  </div>
                </Surface>
              ) : null}

              <div className="flex items-start gap-2 text-[11px] text-[#64748B]">
                <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{scenario.scientific_disclaimer}</span>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
