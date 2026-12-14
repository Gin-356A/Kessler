import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Circle,
  Crosshair,
  Diamond,
  Info,
  OctagonAlert,
  Play,
  RotateCcw,
  ShieldAlert,
  SlidersHorizontal,
  Square,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import {
  assessConjunctionRisk,
  cancelCollisionJob,
  fetchCollisionCapabilities,
  fetchCollisionJobResult,
  fetchCollisionJobStatus,
  submitCollisionJob,
} from '@/api/endpoints';
import { useOptionalTrajectory } from '@/api/useOptionalTrajectory';
import { KesslerApiError } from '@/api/client';
import { CesiumGlobe } from '@/components/globe/CesiumGlobe';
import { GlobeErrorBoundary } from '@/components/globe/GlobeErrorBoundary';
import { RiskRadialDial } from '@/components/telemetry/OrbitalInstruments';
import { PageOrbitalBackdrop } from '@/components/ui/PageOrbitalBackdrop';
import {
  Badge,
  Button,
  Input,
  MetricReadout,
  Select,
} from '@/components/ui/primitives';
import { DAYLIGHT, AIRGLOW_RISK } from '@/lib/airglow';
import { formatCategoryLabel, formatUtcTimestamp } from '@/lib/coordinates';
import { cn } from '@/lib/utils';
import { useMissionControl } from '@/state/missionControlContext';
import type {
  CollisionJobStatusResponse,
  CollisionScreenResponse,
  ConjunctionEvent,
  ConjunctionRiskAssessment,
  RiskLevel,
  SatelliteRecord,
  ScreeningMode,
} from '@/types/api';

type RiskFilter = 'ALL' | 'HIGH_CRIT' | 'MODERATE' | 'LOW';
type SortKey = 'risk' | 'tca' | 'miss' | 'speed';
type WorkflowPhase =
  | 'IDLE'
  | 'SUBMITTING'
  | 'QUEUED'
  | 'RUNNING'
  | 'CANCELLING'
  | 'SCREENING_COMPLETED'
  | 'RETRIEVING_RESULTS'
  | 'ASSESSING_RISK'
  | 'READY'
  | 'FAILED'
  | 'CANCELLED'
  | 'TIMED_OUT'
  | 'EXPIRED';

const INITIAL_VISIBLE_ROWS = 150;
const ACTIVE_JOB_STORAGE_KEY = 'kessler.active_collision_job_v1';

interface StoredActiveJob {
  jobId: string;
  mode: ScreeningMode;
  coarseStepSeconds: number;
}

function readStoredActiveJob(): StoredActiveJob | null {
  try {
    if (typeof window === 'undefined' || !window.sessionStorage) return null;
    const raw = window.sessionStorage.getItem(ACTIVE_JOB_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<StoredActiveJob>;
    if (typeof parsed.jobId === 'string' && parsed.jobId.length > 0) {
      return {
        jobId: parsed.jobId,
        mode: parsed.mode ?? 'satellites_vs_debris',
        coarseStepSeconds: typeof parsed.coarseStepSeconds === 'number' ? parsed.coarseStepSeconds : 60,
      };
    }
  } catch {
    // Ignore storage errors
  }
  return null;
}

function writeStoredActiveJob(job: StoredActiveJob | null): void {
  try {
    if (typeof window === 'undefined' || !window.sessionStorage) return;
    if (job === null) {
      window.sessionStorage.removeItem(ACTIVE_JOB_STORAGE_KEY);
    } else {
      window.sessionStorage.setItem(ACTIVE_JOB_STORAGE_KEY, JSON.stringify(job));
    }
  } catch {
    // Ignore storage errors
  }
}

function formatStageLabel(stage: string): string {
  switch (stage) {
    case 'queued':
      return 'Queued for execution';
    case 'preparing_dataset':
      return 'Preparing catalog snapshot';
    case 'selecting_pairs':
      return 'Selecting eligible pairs';
    case 'propagating':
      return 'Propagating orbital states';
    case 'broad_phase':
      return 'Broad-phase spatial screening';
    case 'refining':
      return 'Refining closest approaches';
    case 'deduplicating':
      return 'Deduplicating conjunction events';
    case 'preparing_results':
      return 'Preparing results';
    case 'cancelling':
      return 'Cancelling job';
    case 'completed':
      return 'Screening completed';
    case 'cancelled':
      return 'Cancelled';
    case 'timed_out':
      return 'Timed out';
    case 'failed':
      return 'Failed';
    default:
      return stage.replace(/_/g, ' ');
  }
}

function isManeuverableEvent(ev: ConjunctionEvent): boolean {
  return ev.object_a.category !== 'debris' || ev.object_b.category !== 'debris';
}

function riskTone(level: RiskLevel | undefined): 'rose' | 'coral' | 'amber' | 'periwinkle' | 'neutral' {
  if (level === 'CRITICAL') return 'rose';
  if (level === 'HIGH') return 'coral';
  if (level === 'MODERATE') return 'amber';
  if (level === 'LOW') return 'periwinkle';
  return 'neutral';
}

function riskColorHex(level: RiskLevel | undefined): string {
  if (level === 'CRITICAL') return AIRGLOW_RISK.CRITICAL.color;
  if (level === 'HIGH') return AIRGLOW_RISK.HIGH.color;
  if (level === 'MODERATE') return AIRGLOW_RISK.MODERATE.color;
  return AIRGLOW_RISK.LOW.color;
}

function riskBarColor(level: RiskLevel | undefined): string {
  if (level === 'CRITICAL') return 'bg-[#C81E4B]';
  if (level === 'HIGH') return 'bg-[#C2410C]';
  if (level === 'MODERATE') return 'bg-[#946200]';
  return 'bg-[#2F4BC0]';
}

function RiskGlyph({ level }: { level: RiskLevel | undefined }) {
  if (level === 'CRITICAL') {
    return <OctagonAlert className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />;
  }
  if (level === 'HIGH') {
    return <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />;
  }
  if (level === 'MODERATE') {
    return <Diamond className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />;
  }
  return <Circle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />;
}

function formatCountdown(seconds: number, hasPassed: boolean): string {
  const abs = Math.abs(seconds);
  const h = Math.floor(abs / 3600);
  const m = Math.floor((abs % 3600) / 60);
  const label = `${h}h ${m}m`;
  return hasPassed ? `${label} ago` : `In ${label}`;
}

export function ConjunctionsView({
  satellites = [],
}: {
  satellites?: readonly SatelliteRecord[];
}) {
  const {
    selectedNoradId,
    selectSatellite,
    setSecondaryNoradId,
    setActiveTab,
    triggerFlyTo,
    clockMode,
    realtimeAnchorMs,
    backendReferenceTimeMs,
    latestScreening,
    setLatestScreening,
    latestRiskByEventId,
    mergeRiskAssessments,
    setDatasetIdentity,
    conjunctionContext,
    setConjunctionContext,
    setSimulationSourceContext,
  } = useMissionControl();

  const [mode, setMode] = useState<ScreeningMode>(latestScreening?.summary.screening_mode ?? 'satellites_vs_debris');
  const [targetNoradInput, setTargetNoradInput] = useState<string>(() =>
    String(latestScreening?.summary.target_norad_id ?? selectedNoradId ?? 25544),
  );
  const [horizonHoursInput, setHorizonHoursInput] = useState<string>(String(latestScreening?.summary.horizon_hours ?? 24));
  const [maxHorizonHours, setMaxHorizonHours] = useState<number>(72);
  const [thresholdKmInput, setThresholdKmInput] = useState<string>(String(latestScreening?.summary.threshold_km ?? 25));
  const [coarseStepSeconds, setCoarseStepSeconds] = useState<number>(latestScreening?.summary.coarse_step_seconds ?? 60);
  const [showParameters, setShowParameters] = useState(false);
  const [workflowPhase, setWorkflowPhase] = useState<WorkflowPhase>('IDLE');
  const [isCancelling, setIsCancelling] = useState(false);
  const [activeJob, setActiveJob] = useState<CollisionJobStatusResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [failedResultJobId, setFailedResultJobId] = useState<string | null>(null);
  const [resultPage, setResultPage] = useState(0);
  const [lastCompletedJobId, setLastCompletedJobId] = useState<string | null>(null);
  const [riskWarningMsg, setRiskWarningMsg] = useState<string | null>(null);
  const [failedRiskIds, setFailedRiskIds] = useState<string[]>([]);
  const [riskProgress, setRiskProgress] = useState<{ completed: number; total: number } | null>(null);
  const [visibleRowLimit, setVisibleRowLimit] = useState<number>(INITIAL_VISIBLE_ROWS);
  const activeRunIdRef = useRef<number>(0);
  const handledTerminalRunRef = useRef<number | null>(null);
  const pollTimeoutRef = useRef<number | null>(null);
  const pollAbortRef = useRef<AbortController | null>(null);
  const resultAbortRef = useRef<AbortController | null>(null);
  const riskAbortRef = useRef<AbortController | null>(null);
  const isMountedRef = useRef<boolean>(true);
  const isScreeningActive =
    workflowPhase === 'SUBMITTING' ||
    workflowPhase === 'QUEUED' ||
    workflowPhase === 'RUNNING' ||
    workflowPhase === 'CANCELLING';
  const isRetrievingResults =
    workflowPhase === 'SCREENING_COMPLETED' || workflowPhase === 'RETRIEVING_RESULTS';
  const isAssessingRisk = workflowPhase === 'ASSESSING_RISK';
  const isRunning = isScreeningActive || isRetrievingResults;
  const [inspectedEventId, setInspectedEventId] = useState<string | null>(conjunctionContext.eventId);
  const [riskFilter, setRiskFilter] = useState<RiskFilter>('ALL');
  const [maneuverableOnly, setManeuverableOnly] = useState(false);
  const [workloadRecoverable, setWorkloadRecoverable] = useState<'step_120' | 'satellites_vs_debris' | null>(null);
  const [sortBy, setSortBy] = useState<SortKey>('risk');
  const [showNotice, setShowNotice] = useState(false);
  const [approachOffsetMin, setApproachOffsetMin] = useState<number>(0);

  const horizonHours = useMemo(() => {
    const n = Number(horizonHoursInput);
    if (!Number.isFinite(n) || horizonHoursInput.trim() === '') return 24;
    return n;
  }, [horizonHoursInput]);

  const thresholdKm = useMemo(() => {
    const n = Number(thresholdKmInput);
    if (!Number.isFinite(n) || thresholdKmInput.trim() === '') return 25;
    return n;
  }, [thresholdKmInput]);

  const events = latestScreening?.events ?? [];
  const summary = latestScreening?.summary;

  const maneuverableEvents = useMemo(() => events.filter(isManeuverableEvent), [events]);
  const firstManeuverable = maneuverableEvents[0] ?? null;

  const inspectedEvent: ConjunctionEvent | undefined =
    events.find((e) => e.event_id === inspectedEventId) ??
    events.find((e) => e.event_id === conjunctionContext.eventId) ??
    firstManeuverable ??
    events[0];

  const inspectedRisk: ConjunctionRiskAssessment | undefined = inspectedEvent
    ? latestRiskByEventId[inspectedEvent.event_id]
    : undefined;

  const encounterStartTime = useMemo(() => {
    if (!inspectedEvent) return null;
    const tcaMs = Date.parse(inspectedEvent.tca_utc);
    if (!Number.isFinite(tcaMs)) return null;
    return new Date(tcaMs - 55 * 60_000).toISOString();
  }, [inspectedEvent?.tca_utc]);

  const primaryEncounterTraj = useOptionalTrajectory({
    noradId: inspectedEvent?.object_a.norad_cat_id ?? null,
    startTime: encounterStartTime,
    durationHours: 2,
    stepSeconds: 60,
    enabled: Boolean(inspectedEvent),
  });

  const secondaryEncounterTraj = useOptionalTrajectory({
    noradId: inspectedEvent?.object_b.norad_cat_id ?? null,
    startTime: encounterStartTime,
    durationHours: 2,
    stepSeconds: 60,
    enabled: Boolean(inspectedEvent),
  });

  const clearPolling = useCallback(() => {
    if (pollTimeoutRef.current !== null) {
      window.clearTimeout(pollTimeoutRef.current);
      pollTimeoutRef.current = null;
    }
    if (pollAbortRef.current) {
      pollAbortRef.current.abort();
      pollAbortRef.current = null;
    }
  }, []);

  const clearDownstreamRequests = useCallback(() => {
    if (resultAbortRef.current) {
      resultAbortRef.current.abort();
      resultAbortRef.current = null;
    }
    if (riskAbortRef.current) {
      riskAbortRef.current.abort();
      riskAbortRef.current = null;
    }
  }, []);

  const runRiskAssessmentForIds = useCallback(
    async (idsToAssess: string[], referenceTimeUtc: string, runId: number) => {
      if (!isMountedRef.current || runId !== activeRunIdRef.current) return;
      if (idsToAssess.length === 0) {
        setWorkflowPhase('READY');
        setRiskProgress(null);
        setFailedRiskIds([]);
        setRiskWarningMsg(null);
        writeStoredActiveJob(null);
        return;
      }

      riskAbortRef.current?.abort();
      const riskController = new AbortController();
      riskAbortRef.current = riskController;

      setWorkflowPhase('ASSESSING_RISK');
      setRiskWarningMsg(null);
      setFailedRiskIds([]);
      setRiskProgress({ completed: 0, total: idsToAssess.length });

      const failedIds: string[] = [];
      let completedCount = 0;

      try {
        for (let i = 0; i < idsToAssess.length; i += 100) {
          if (!isMountedRef.current || runId !== activeRunIdRef.current || riskController.signal.aborted) {
            return;
          }
          const batchIds = idsToAssess.slice(i, i + 100);
          try {
            const riskRes = await assessConjunctionRisk(
              {
                conjunctionEventIds: batchIds,
                referenceTimeUtc,
              },
              riskController.signal,
            );
            if (!isMountedRef.current || runId !== activeRunIdRef.current) return;
            mergeRiskAssessments(riskRes.assessments);
          } catch (err) {
            if (err instanceof DOMException && err.name === 'AbortError') {
              const remaining = idsToAssess.slice(i);
              failedIds.push(...remaining);
              if (isMountedRef.current && runId === activeRunIdRef.current) {
                setFailedRiskIds(failedIds);
                setRiskWarningMsg(
                  `Risk assessment stopped (${completedCount}/${idsToAssess.length} evaluated). Screening results remain valid.`,
                );
              }
              return;
            }
            failedIds.push(...batchIds);
          }
          completedCount += batchIds.length;
          if (isMountedRef.current && runId === activeRunIdRef.current) {
            setRiskProgress({ completed: completedCount, total: idsToAssess.length });
          }
        }

        if (!isMountedRef.current || runId !== activeRunIdRef.current) return;
        setFailedRiskIds(failedIds);
        if (failedIds.length > 0) {
          setRiskWarningMsg(
            `Risk assessment could not score ${failedIds.length} of ${idsToAssess.length} events. Valid screening results are preserved.`,
          );
        }
        setWorkflowPhase('READY');
        writeStoredActiveJob(null);
      } finally {
        if (riskAbortRef.current === riskController) {
          riskAbortRef.current = null;
        }
        if (isMountedRef.current && runId === activeRunIdRef.current) {
          setRiskProgress(null);
        }
      }
    },
    [mergeRiskAssessments],
  );

  const applyCompletedScreening = useCallback(
    async (res: CollisionScreenResponse, runId: number) => {
      if (!isMountedRef.current || runId !== activeRunIdRef.current) return;
      if (res.events.some((event) => event.dataset_id !== res.summary.dataset_id)) {
        setErrorMsg('Encounter dataset differs from the screening summary. Rerun screening.');
        setWorkflowPhase('IDLE');
        return;
      }
      setLatestScreening(res);
      setDatasetIdentity(res.summary.dataset_id);
      setManeuverableOnly(false);
      setVisibleRowLimit(INITIAL_VISIBLE_ROWS);
      setFailedResultJobId(null);
      const firstMan = res.events.find(isManeuverableEvent);
      setInspectedEventId(firstMan?.event_id ?? res.events[0]?.event_id ?? null);

      const allIds = [
        ...res.events.filter(isManeuverableEvent),
        ...res.events.filter((e) => !isManeuverableEvent(e)),
      ].map((e) => e.event_id);
      await runRiskAssessmentForIds(allIds, res.summary.evaluation_reference_time_utc, runId);
    },
    [runRiskAssessmentForIds, setDatasetIdentity, setLatestScreening],
  );

  const retrieveAndApplyResult = useCallback(
    async (jobId: string, runId: number, page = 0) => {
      if (!isMountedRef.current || runId !== activeRunIdRef.current) return;
      setErrorMsg(null);
      resultAbortRef.current?.abort();
      const resultController = new AbortController();
      resultAbortRef.current = resultController;

      setWorkflowPhase('RETRIEVING_RESULTS');
      setIsCancelling(false);
      setFailedResultJobId(null);

      try {
        const resultRes = page === 0
          ? await fetchCollisionJobResult(jobId, resultController.signal)
          : await fetchCollisionJobResult(jobId, resultController.signal, page);
        if (!isMountedRef.current || runId !== activeRunIdRef.current || resultController.signal.aborted) return;
        setActiveJob(null);
        if (resultRes.summary.completeness === 'failed') {
          writeStoredActiveJob(null);
          setWorkflowPhase('FAILED');
          setErrorMsg('Screening failed. No assessment is available for this request. ' + resultRes.summary.warnings.join(' '));
          return;
        }
        setResultPage(page);
        setLastCompletedJobId(jobId);
        await applyCompletedScreening(resultRes, runId);
      } catch (err) {
        if (!isMountedRef.current || runId !== activeRunIdRef.current) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setActiveJob(null);
        if (err instanceof KesslerApiError && err.status === 410) {
          writeStoredActiveJob(null);
          setWorkflowPhase('EXPIRED');
          setErrorMsg('Screening job results expired before retrieval. Please run screening again.');
          return;
        }
        if (err instanceof KesslerApiError && err.status === 404) {
          writeStoredActiveJob(null);
          setWorkflowPhase('FAILED');
          setErrorMsg('Screening job was not found on the server. Please run screening again.');
          return;
        }
        if (err instanceof KesslerApiError && err.status === 403) {
          writeStoredActiveJob(null);
          setWorkflowPhase('FAILED');
          setErrorMsg('Session mismatch prevented retrieving this screening result.');
          return;
        }
        setFailedResultJobId(jobId);
        setWorkflowPhase('FAILED');
        setErrorMsg(
          err instanceof KesslerApiError
            ? `Screening completed, but result retrieval failed: ${err.detail}`
            : 'Screening completed, but result retrieval failed. Check backend connectivity and retry.',
        );
      } finally {
        if (resultAbortRef.current === resultController) {
          resultAbortRef.current = null;
        }
      }
    },
    [applyCompletedScreening],
  );

  const startPollingJob = useCallback(
    (jobId: string, runId: number, effectiveMode: ScreeningMode, effectiveStep: number) => {
      clearPolling();
      let pollCount = 0;

      const scheduleNext = () => {
        if (!isMountedRef.current || runId !== activeRunIdRef.current) return;
        const delayMs = pollCount < 10 ? 1000 : 2000;
        pollTimeoutRef.current = window.setTimeout(() => {
          void pollOnce();
        }, delayMs);
      };

      const pollOnce = async () => {
        if (!isMountedRef.current || runId !== activeRunIdRef.current) return;
        pollCount += 1;
        const controller = new AbortController();
        pollAbortRef.current = controller;

        try {
          const statusRes = await fetchCollisionJobStatus(jobId, controller.signal);
          if (!isMountedRef.current || runId !== activeRunIdRef.current) return;
          setActiveJob(statusRes);
          const normalizedStatus = String(statusRes.status ?? '').toLowerCase();

          if (normalizedStatus === 'completed' || normalizedStatus === 'incomplete') {
            if (handledTerminalRunRef.current === runId) return;
            handledTerminalRunRef.current = runId;
            clearPolling();
            setWorkflowPhase('SCREENING_COMPLETED');
            await retrieveAndApplyResult(jobId, runId);
            return;
          }

          if (normalizedStatus === 'cancelled') {
            if (handledTerminalRunRef.current === runId) return;
            handledTerminalRunRef.current = runId;
            clearPolling();
            writeStoredActiveJob(null);
            setIsCancelling(false);
            setActiveJob(null);
            setWorkflowPhase('CANCELLED');
            setErrorMsg('Screening job was cancelled.');
            return;
          }

          if (normalizedStatus === 'timed_out' || normalizedStatus === 'failed' || normalizedStatus === 'expired') {
            if (handledTerminalRunRef.current === runId) return;
            handledTerminalRunRef.current = runId;
            clearPolling();
            writeStoredActiveJob(null);
            setIsCancelling(false);
            setActiveJob(null);
            setWorkflowPhase(
              normalizedStatus === 'timed_out'
                ? 'TIMED_OUT'
                : normalizedStatus === 'expired'
                  ? 'EXPIRED'
                  : 'FAILED',
            );
            if (statusRes.error?.status_code === 422 && effectiveMode === 'all_pairs') {
              setWorkloadRecoverable(effectiveStep < 120 ? 'step_120' : 'satellites_vs_debris');
            }
            setErrorMsg(
              statusRes.error?.message ?? `Screening job ended with status: ${normalizedStatus}.`,
            );
            return;
          }

          if (normalizedStatus === 'cancelling') {
            setWorkflowPhase('CANCELLING');
          } else if (normalizedStatus === 'queued') {
            setWorkflowPhase('QUEUED');
          } else {
            setWorkflowPhase('RUNNING');
          }

          scheduleNext();
        } catch (err) {
          if (!isMountedRef.current || runId !== activeRunIdRef.current) return;
          if (err instanceof DOMException && err.name === 'AbortError') return;
          if (err instanceof KesslerApiError && (err.status === 404 || err.status === 410)) {
            clearPolling();
            writeStoredActiveJob(null);
            setIsCancelling(false);
            setActiveJob(null);
            setWorkflowPhase(err.status === 410 ? 'EXPIRED' : 'FAILED');
            setErrorMsg('Screening job expired or is no longer available. Please run screening again.');
            return;
          }
          if (err instanceof KesslerApiError && err.status === 403) {
            clearPolling();
            writeStoredActiveJob(null);
            setIsCancelling(false);
            setActiveJob(null);
            setWorkflowPhase('FAILED');
            setErrorMsg('Session mismatch prevented checking this screening job.');
            return;
          }
          scheduleNext();
        }
      };

      void pollOnce();
    },
    [clearPolling, retrieveAndApplyResult],
  );

  useEffect(() => {
    let active = true;
    const capController = new AbortController();
    void fetchCollisionCapabilities(capController.signal)
      .then((caps) => {
        if (active && Number.isFinite(caps.bg_max_horizon_hours) && caps.bg_max_horizon_hours >= 24) {
          setMaxHorizonHours(Math.min(168, Math.round(caps.bg_max_horizon_hours)));
        }
      })
      .catch(() => {
        // Keep conservative 72h default if capabilities endpoint is unavailable
      });
    return () => {
      active = false;
      capController.abort();
    };
  }, []);

  useEffect(() => {
    isMountedRef.current = true;
    const saved = readStoredActiveJob();
    if (saved) {
      const runId = ++activeRunIdRef.current;
      handledTerminalRunRef.current = null;
      setWorkflowPhase('RUNNING');
      startPollingJob(saved.jobId, runId, saved.mode, saved.coarseStepSeconds);
    }
    return () => {
      isMountedRef.current = false;
      clearPolling();
      clearDownstreamRequests();
    };
  }, [clearDownstreamRequests, clearPolling, startPollingJob]);

  const handleRunScreening = async (override?: { mode?: ScreeningMode; coarseStepSeconds?: number }) => {
    const effectiveMode = override?.mode ?? mode;
    const effectiveStep = override?.coarseStepSeconds ?? coarseStepSeconds;
    setErrorMsg(null);
    setRiskWarningMsg(null);
    setFailedRiskIds([]);
    setFailedResultJobId(null);
    setWorkloadRecoverable(null);
    if (!horizonHoursInput.trim() || !Number.isInteger(Number(horizonHoursInput)) ||
        horizonHours < 1 || horizonHours > maxHorizonHours || !thresholdKmInput.trim() ||
        !Number.isFinite(Number(thresholdKmInput)) || thresholdKm < 0.1 || thresholdKm > 100) {
      setErrorMsg(`Choose a whole horizon from 1 to ${maxHorizonHours} hours and a threshold from 0.1 to 100 km.`);
      setShowParameters(true);
      return;
    }
    const parsedTarget = Number.parseInt(targetNoradInput, 10);
    if (effectiveMode === 'single_vs_all' && (!Number.isFinite(parsedTarget) || parsedTarget <= 0)) {
      setErrorMsg('Enter a valid positive Target NORAD ID for Single vs all screening.');
      setShowParameters(true);
      return;
    }

    clearPolling();
    clearDownstreamRequests();
    const runId = ++activeRunIdRef.current;
    handledTerminalRunRef.current = null;
    setWorkflowPhase('SUBMITTING');
    setIsCancelling(false);
    setActiveJob(null);
    try {
      const startIso =
        clockMode === 'realtime'
          ? realtimeAnchorMs !== null
            ? new Date().toISOString()
            : undefined
          : backendReferenceTimeMs
            ? new Date(backendReferenceTimeMs).toISOString()
            : undefined;
      const idempotencyKey =
        typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
          ? crypto.randomUUID()
          : `kessler_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;

      const job = await submitCollisionJob({
        mode: effectiveMode,
        startTime: startIso,
        horizonHours,
        thresholdKm,
        coarseStepSeconds: effectiveStep,
        targetNoradId: effectiveMode === 'single_vs_all' ? parsedTarget : undefined,
        limit: effectiveMode === 'all_pairs' ? 1000 : 250,
        idempotencyKey,
      });
      if (!isMountedRef.current || runId !== activeRunIdRef.current) return;

      const normalizedStatus = String(job.status ?? '').toLowerCase();
      if (normalizedStatus === 'completed' || normalizedStatus === 'incomplete') {
        handledTerminalRunRef.current = runId;
        writeStoredActiveJob({
          jobId: job.job_id,
          mode: effectiveMode,
          coarseStepSeconds: effectiveStep,
        });
        setActiveJob(job);
        await retrieveAndApplyResult(job.job_id, runId);
        return;
      }

      setActiveJob(job);
      setWorkflowPhase(normalizedStatus === 'queued' ? 'QUEUED' : 'RUNNING');
      writeStoredActiveJob({
        jobId: job.job_id,
        mode: effectiveMode,
        coarseStepSeconds: effectiveStep,
      });
      startPollingJob(job.job_id, runId, effectiveMode, effectiveStep);
    } catch (err) {
      if (!isMountedRef.current || runId !== activeRunIdRef.current) return;
      writeStoredActiveJob(null);
      setWorkflowPhase('FAILED');
      setActiveJob(null);
      if (err instanceof KesslerApiError) {
        if (err.status === 422 && effectiveMode === 'all_pairs') {
          setWorkloadRecoverable(effectiveStep < 120 ? 'step_120' : 'satellites_vs_debris');
        }
        setErrorMsg(
          err.isRateLimited
            ? `${err.detail} (HTTP 429). Wait ${err.retryAfterSeconds ?? 5}s before re-running.`
            : `${err.detail} Open Parameters to adjust inputs and try again.`,
        );
      } else {
        setErrorMsg(err instanceof Error ? err.message : 'Conjunction screening failed. Check backend connectivity.');
      }
    }
  };

  const handleCancelScreening = async () => {
    if (!activeJob || isCancelling || !isScreeningActive) return;
    const runId = activeRunIdRef.current;
    setIsCancelling(true);
    try {
      const updated = await cancelCollisionJob(activeJob.job_id);
      if (!isMountedRef.current || runId !== activeRunIdRef.current) return;
      setActiveJob(updated);
      const normalizedStatus = String(updated.status ?? '').toLowerCase();
      if (normalizedStatus === 'cancelled') {
        handledTerminalRunRef.current = runId;
        clearPolling();
        writeStoredActiveJob(null);
        setIsCancelling(false);
        setActiveJob(null);
        setWorkflowPhase('CANCELLED');
        setErrorMsg('Screening job was cancelled.');
      } else if (normalizedStatus === 'cancelling') {
        setWorkflowPhase('CANCELLING');
      }
    } catch (err) {
      if (!isMountedRef.current || runId !== activeRunIdRef.current) return;
      setIsCancelling(false);
      setErrorMsg(
        err instanceof KesslerApiError
          ? err.detail
          : 'Failed to cancel screening job.',
      );
    }
  };

  const handleStopRiskAssessment = () => {
    riskAbortRef.current?.abort();
  };

  const handleRetryRiskAssessment = () => {
    if (!latestScreening || failedRiskIds.length === 0 || isAssessingRisk) return;
    const runId = ++activeRunIdRef.current;
    void runRiskAssessmentForIds(
      failedRiskIds,
      latestScreening.summary.evaluation_reference_time_utc,
      runId,
    );
  };

  const handleRetryResultRetrieval = () => {
    if (!failedResultJobId || isRunning) return;
    const runId = ++activeRunIdRef.current;
    setErrorMsg(null);
    void retrieveAndApplyResult(failedResultJobId, runId);
  };

  const handleAssessSingle = async (eventId: string) => {
    setWorkflowPhase('ASSESSING_RISK');
    setErrorMsg(null);
    try {
      const riskRes = await assessConjunctionRisk({
        conjunctionEventIds: [eventId],
        referenceTimeUtc: latestScreening?.summary.evaluation_reference_time_utc,
      });
      mergeRiskAssessments(riskRes.assessments);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Risk assessment failed. Try again in a few seconds.');
    } finally {
      setWorkflowPhase('READY');
    }
  };

  const bindEvent = (ev: ConjunctionEvent) => {
    const primaryObj = ev.object_a.category !== 'debris' ? ev.object_a : ev.object_b;
    const secondaryObj = primaryObj === ev.object_a ? ev.object_b : ev.object_a;
    setConjunctionContext({
      eventId: ev.event_id,
      primaryNoradId: primaryObj.norad_cat_id,
      secondaryNoradId: secondaryObj.norad_cat_id,
      tcaUtc: ev.tca_utc,
      datasetId: ev.dataset_id,
    });
    selectSatellite(primaryObj.norad_cat_id);
    setSecondaryNoradId(secondaryObj.norad_cat_id);
    setInspectedEventId(ev.event_id);
  };

  const filteredAndSortedEvents = useMemo(() => {
    const filtered = events.filter((ev) => {
      if (maneuverableOnly && !isManeuverableEvent(ev)) return false;
      if (riskFilter === 'ALL') return true;
      const level = latestRiskByEventId[ev.event_id]?.risk_classification;
      if (riskFilter === 'HIGH_CRIT') return level === 'CRITICAL' || level === 'HIGH';
      if (riskFilter === 'MODERATE') return level === 'MODERATE';
      return level === 'LOW';
    });
    const list = [...filtered];
    list.sort((a, b) => {
      if (sortBy === 'risk') {
        const ra = latestRiskByEventId[a.event_id]?.risk_score ?? -1;
        const rb = latestRiskByEventId[b.event_id]?.risk_score ?? -1;
        if (rb !== ra) return rb - ra;
      }
      if (sortBy === 'tca') return a.time_until_tca_seconds - b.time_until_tca_seconds;
      if (sortBy === 'speed') return b.relative_speed_km_s - a.relative_speed_km_s;
      return a.minimum_separation_km - b.minimum_separation_km;
    });
    return list;
  }, [events, latestRiskByEventId, maneuverableOnly, riskFilter, sortBy]);

  const timelineScatterData = useMemo(
    () =>
      events.map((ev) => {
        const risk = latestRiskByEventId[ev.event_id];
        return {
          eventId: ev.event_id,
          hoursToTca: Number((ev.time_until_tca_seconds / 3600).toFixed(2)),
          missKm: Number(ev.minimum_separation_km.toFixed(3)),
          relSpeed: Number(ev.relative_speed_km_s.toFixed(2)),
          pairLabel: `${ev.object_a.object_name} vs ${ev.object_b.object_name}`,
          riskLevel: risk?.risk_classification,
          riskScore: risk?.risk_score ?? null,
        };
      }),
    [events, latestRiskByEventId],
  );

  const tierCounts = useMemo(() => {
    let highCrit = 0;
    let moderate = 0;
    let low = 0;
    for (const ev of events) {
      const level = latestRiskByEventId[ev.event_id]?.risk_classification;
      if (level === 'CRITICAL' || level === 'HIGH') highCrit += 1;
      else if (level === 'MODERATE') moderate += 1;
      else if (level === 'LOW') low += 1;
    }
    return { highCrit, moderate, low };
  }, [events, latestRiskByEventId]);

  const contributionData = inspectedRisk
    ? [
        {
          axis: 'Separation',
          score: Number(inspectedRisk.score_contributions.separation_score.toFixed(1)),
          weightPct: Math.round(inspectedRisk.score_contributions.separation_weight * 100),
        },
        {
          axis: 'Urgency',
          score: Number(inspectedRisk.score_contributions.urgency_score.toFixed(1)),
          weightPct: Math.round(inspectedRisk.score_contributions.urgency_weight * 100),
        },
        {
          axis: 'Rel speed',
          score: Number(inspectedRisk.score_contributions.relative_velocity_score.toFixed(1)),
          weightPct: Math.round(inspectedRisk.score_contributions.relative_velocity_weight * 100),
        },
      ]
    : [];

  return (
    <div id="main-workspace" className="relative flex-1 flex flex-col">
      <PageOrbitalBackdrop variant="conjunctions" />

      <div className="relative z-10 mx-auto flex w-full max-w-[1680px] flex-1 flex-col gap-6 px-4 py-6 md:px-8">
        {/* Frosted Command Ribbon: 1 primary action + 2 quiet controls */}
        <section className="glass-panel rounded-2xl px-6 py-5 space-y-5">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div className="space-y-1.5 max-w-2xl">
              <h1 className="font-display text-3xl sm:text-4xl font-semibold tracking-tight text-[#0B1220]">
                Close-approach surveillance
              </h1>
              <p className="text-base text-[#3B4558]">
                Screen predicted orbital crossings ahead ({horizonHours} h window, {thresholdKm} km threshold). Alerts measure geometric proximity, not collision probability.
              </p>
            </div>

            {/* Strictly 1 Primary Button + 2 Controls */}
            <div className="flex flex-wrap items-center gap-3">
              <Button
                size="md"
                variant={showParameters ? 'activeGlass' : 'default'}
                aria-pressed={showParameters}
                onClick={() => setShowParameters((v) => !v)}
              >
                <SlidersHorizontal className="h-4 w-4" aria-hidden="true" />
                <span>Parameters</span>
              </Button>
              <Button
                size="md"
                variant={showNotice ? 'activeGlass' : 'default'}
                aria-pressed={showNotice}
                onClick={() => setShowNotice((v) => !v)}
              >
                <Info className="h-4 w-4" aria-hidden="true" />
                <span>Risk methodology</span>
              </Button>
              <Button variant="primary" size="md" onClick={() => void handleRunScreening()} disabled={isRunning}>
                <Play className="h-4 w-4" aria-hidden="true" />
                <span>
                  {isRetrievingResults
                    ? 'Retrieving results...'
                    : isScreeningActive
                      ? 'Screening...'
                      : 'Run screening'}
                </span>
              </Button>
              {isScreeningActive && activeJob ? (
                <Button
                  size="md"
                  variant="default"
                  onClick={() => void handleCancelScreening()}
                  disabled={isCancelling || workflowPhase === 'CANCELLING'}
                >
                  <Square className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>
                    {isCancelling || workflowPhase === 'CANCELLING' ? 'Cancelling...' : 'Cancel'}
                  </span>
                </Button>
              ) : null}
            </div>
          </div>

          {isRetrievingResults ? (
            <div
              role="status"
              aria-live="polite"
              className="rounded-xl border border-[#0B1220]/12 bg-[#FFFFFF]/80 px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-sm"
            >
              <div className="flex items-center gap-2">
                <Badge tone="mint">SCREENING COMPLETED</Badge>
                <span className="font-medium text-[#0B1220]">Retrieving screening results...</span>
              </div>
              <span className="font-mono text-xs text-[#3B4558]">100%</span>
            </div>
          ) : isScreeningActive && activeJob ? (
            <div
              role="status"
              aria-live="polite"
              className="rounded-xl border border-[#0B1220]/12 bg-[#FFFFFF]/80 px-4 py-3 space-y-2"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge tone={workflowPhase === 'CANCELLING' ? 'amber' : 'neutral'}>
                    {String(activeJob.status ?? workflowPhase).toUpperCase()}
                  </Badge>
                  <span className="font-medium text-[#0B1220]">
                    {formatStageLabel(activeJob.progress.stage)}
                  </span>
                  {activeJob.status === 'queued' && activeJob.queue_position !== null ? (
                    <span className="text-[#3B4558]">(Queue position {activeJob.queue_position})</span>
                  ) : null}
                </div>
                <div className="flex items-center gap-3 font-mono text-xs text-[#3B4558] tabular-nums">
                  {['broad_phase', 'propagating', 'refining'].includes(activeJob.progress.stage) &&
                  activeJob.progress.completed_units != null && activeJob.progress.total_units != null ? (
                    <span>{activeJob.progress.completed_units}/{activeJob.progress.total_units}{' '}
                      {activeJob.progress.stage === 'refining' ? 'candidates' : 'coarse intervals'}</span>
                  ) : null}
                  {activeJob.progress.percent !== null ? (
                    <span>{activeJob.progress.percent.toFixed(0)}%</span>
                  ) : null}
                  {activeJob.elapsed_execution_seconds !== null ? (
                    <span>{activeJob.elapsed_execution_seconds.toFixed(1)}s</span>
                  ) : activeJob.queue_wait_seconds > 0 ? (
                    <span>Wait {activeJob.queue_wait_seconds.toFixed(1)}s</span>
                  ) : null}
                </div>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#0B1220]/10">
                <div
                  className={cn(
                    'h-full rounded-full transition-all duration-300',
                    workflowPhase === 'CANCELLING' ? 'bg-amber-500' : 'bg-[#0B1220]',
                    activeJob.progress.percent === null ? 'w-1/3 animate-pulse' : '',
                  )}
                  style={
                    activeJob.progress.percent !== null
                      ? { width: `${Math.min(100, Math.max(0, activeJob.progress.percent))}%` }
                      : undefined
                  }
                />
              </div>
            </div>
          ) : isAssessingRisk ? (
            <div
              role="status"
              aria-live="polite"
              className="rounded-xl border border-[#0B1220]/12 bg-[#FFFFFF]/80 px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-sm text-[#3B4558]"
            >
              <span>
                Assessing heuristic risk scores
                {riskProgress ? ` (${riskProgress.completed}/${riskProgress.total} events)` : '...'}
              </span>
              <Button size="sm" variant="default" onClick={handleStopRiskAssessment}>
                Stop risk assessment
              </Button>
            </div>
          ) : null}

          {showNotice ? (
            <div className="border-l-2 border-l-[#0B1220] bg-[#FFFFFF]/85 px-4 py-3.5 text-base text-[#3B4558] leading-relaxed rounded-r-xl">
              <strong className="text-[#0B1220]">Methodology disclosure:</strong> Risk scores (0–100) are heuristic engineering weights combining miss distance, urgency until TCA, and closing velocity. Public GP/OMM states exclude covariance matrices and hard-body radii, so operational Probability of Collision (Pc) cannot be computed.
            </div>
          ) : null}

          {showParameters ? (
            <section
              aria-label="Screening parameters"
              className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4 border-t border-[#0B1220]/12 pt-5 items-end"
            >
              <div>
                <label htmlFor="screen-mode" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                  Screening mode
                </label>
                <Select
                  id="screen-mode"
                  value={mode}
                  onChange={(e) => setMode(e.target.value as ScreeningMode)}
                  className="w-full"
                >
                  <option value="satellites_vs_debris">Satellites vs debris</option>
                  <option value="satellites_vs_satellites">Satellites vs satellites</option>
                  <option value="single_vs_all">Single vs all</option>
                  <option value="all_pairs">All pairs</option>
                </Select>
              </div>

              <div>
                <label htmlFor="screen-target" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                  Target NORAD
                </label>
                <Input
                  id="screen-target"
                  type="number"
                  min={1}
                  list="conjunction-target-catalog"
                  disabled={mode !== 'single_vs_all'}
                  value={targetNoradInput}
                  onChange={(e) => setTargetNoradInput(e.target.value)}
                />
                {satellites.length > 0 ? (
                  <datalist id="conjunction-target-catalog">
                    {satellites.slice(0, 80).map((s) => (
                      <option key={s.norad_cat_id} value={s.norad_cat_id}>
                        {s.object_name} ({formatCategoryLabel(s.category)})
                      </option>
                    ))}
                  </datalist>
                ) : null}
              </div>

              <div>
                <label htmlFor="screen-horizon" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                  Horizon (hours{maxHorizonHours > 72 ? ', up to 7 d' : ''})
                </label>
                <Input
                  id="screen-horizon"
                  type="number"
                  min={1}
                  max={maxHorizonHours}
                  step={1}
                  value={horizonHoursInput}
                  onChange={(e) => setHorizonHoursInput(e.target.value)}
                />
                {maxHorizonHours >= 168 ? (
                  <div className="mt-1.5 flex flex-wrap gap-1.5">
                    {[24, 72, 168].map((h) => (
                      <button
                        key={h}
                        type="button"
                        onClick={() => setHorizonHoursInput(String(h))}
                        className={cn(
                          'rounded-md border px-2 py-0.5 text-xs font-medium transition-colors',
                          horizonHours === h
                            ? 'border-[#0B1220] bg-[#0B1220] text-white'
                            : 'border-[#0B1220]/20 bg-white text-[#3B4558] hover:border-[#0B1220]',
                        )}
                      >
                        {h === 168 ? '168 h (7 d)' : `${h} h`}
                      </button>
                    ))}
                  </div>
                ) : null}
              </div>

              <div>
                <label htmlFor="screen-threshold" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                  Threshold (km)
                </label>
                <Input
                  id="screen-threshold"
                  type="number"
                  min={0.1}
                  max={100}
                  step={0.5}
                  value={thresholdKmInput}
                  onChange={(e) => setThresholdKmInput(e.target.value)}
                />
              </div>

              <div>
                <label htmlFor="screen-step" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                  Coarse step (s)
                </label>
                <Select
                  id="screen-step"
                  value={coarseStepSeconds}
                  onChange={(e) => setCoarseStepSeconds(Number(e.target.value))}
                  className="w-full"
                >
                  <option value={30}>30 s</option>
                  <option value={60}>60 s</option>
                  <option value={120}>120 s</option>
                </Select>
              </div>
            </section>
          ) : null}

          {horizonHours > 72 ? (
            <div className="border-l-2 border-l-amber-500 bg-amber-50/80 px-3.5 py-2 text-xs text-amber-900 rounded-r-lg">
              Extended 7-day horizon ({horizonHours} h): SGP4 prediction uncertainty grows over multi-day spans, particularly for aged orbital elements.
            </div>
          ) : null}

          {summary && (errorMsg || isScreeningActive) ? (
            <p className="text-xs text-amber-800">Showing the previous assessment while the current request has no result.</p>
          ) : null}
          {summary ? (
            <div className="flex flex-wrap items-center gap-2.5 text-sm">
              <Badge tone={summary.completeness === 'complete' ? 'mint' : 'amber'}>
                Screening {summary.completeness} ({summary.fully_screened_pairs}/{summary.eligible_pairs} pairs)
              </Badge>
              {events.length > 0 ? (
                <>
                  <Badge tone="neutral">
                    {maneuverableEvents.length} {maneuverableEvents.length === 1 ? 'pair' : 'pairs'} with spacecraft
                  </Badge>
                  <span className="text-xs text-slate-700">Maneuver capability and solution validity require separate checks.</span>
                </>
              ) : null}
              <span className="text-xs">
                {summary.screening_mode.replaceAll('_', ' ')} ? {summary.threshold_km} km ? {summary.horizon_hours} h requested at {summary.coarse_step_seconds} s
                {summary.completeness === 'complete'
                  ? ` / ${summary.horizon_hours} h fully screened`
                  : ` / incomplete, ${summary.unexamined_intervals} unexamined pair intervals`}
              </span>
              {summary.is_truncated && lastCompletedJobId && summary.retained_events > summary.result_limit ? (
                <div className="flex items-center gap-2">
                  <Button size="sm" variant="ghost" disabled={isRunning || isAssessingRisk || resultPage === 0}
                    onClick={() => void retrieveAndApplyResult(lastCompletedJobId, activeRunIdRef.current, resultPage - 1)}>
                    Previous page
                  </Button>
                  Page {resultPage + 1} of {Math.ceil(summary.retained_events / summary.result_limit)}
                  <Button size="sm" variant="ghost"
                    disabled={isRunning || isAssessingRisk || (resultPage + 1) * summary.result_limit >= summary.retained_events}
                    onClick={() => void retrieveAndApplyResult(lastCompletedJobId, activeRunIdRef.current, resultPage + 1)}>
                    Next page
                  </Button>
                </div>
              ) : null}
              {summary.is_truncated ? (
                <Badge tone="amber">
                  Showing {summary.returned_events} of {summary.total_events_detected} detected (truncated)
                </Badge>
              ) : null}
              <Badge tone="neutral">Dataset {summary.dataset_id.slice(0, 8)}</Badge>
              {summary.completeness !== 'complete' && summary.warnings.length > 0 ? (
                <span className="text-xs text-[#946200]">{summary.warnings[0]}</span>
              ) : null}
            </div>
          ) : null}

          {riskWarningMsg ? (
            <div
              role="status"
              className="flex flex-wrap items-center justify-between gap-3 border-l-2 border-l-amber-600 bg-amber-50 p-3.5 text-sm text-amber-900 rounded-r-xl"
            >
              <div className="flex items-start gap-2.5 min-w-0">
                <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
                <span>{riskWarningMsg}</span>
              </div>
              {failedRiskIds.length > 0 ? (
                <Button size="sm" variant="default" disabled={isAssessingRisk} onClick={handleRetryRiskAssessment}>
                  Retry risk assessment
                </Button>
              ) : null}
            </div>
          ) : null}

          {errorMsg ? (
            <div
              role="alert"
              className="flex flex-wrap items-center justify-between gap-3 border-l-2 border-l-[#C81E4B] bg-[#FFF1F4] p-3.5 text-base text-[#C81E4B] rounded-r-xl"
            >
              <div className="flex items-start gap-2.5 min-w-0">
                <AlertTriangle className="h-5 w-5 shrink-0 mt-0.5" aria-hidden="true" />
                <span>{errorMsg}</span>
              </div>
              {failedResultJobId ? (
                <Button size="sm" variant="default" disabled={isRunning} onClick={handleRetryResultRetrieval}>
                  Retry result retrieval
                </Button>
              ) : null}
              {workloadRecoverable ? (
                <div className="flex flex-wrap items-center gap-2 shrink-0">
                  {workloadRecoverable === 'step_120' ? (
                    <Button
                      size="sm"
                      variant="default"
                      disabled={isRunning}
                      onClick={() => {
                        setCoarseStepSeconds(120);
                        void handleRunScreening({ coarseStepSeconds: 120 });
                      }}
                    >
                      Retry with 120 s step
                    </Button>
                  ) : null}
                  <Button
                    size="sm"
                    variant="ink"
                    disabled={isRunning}
                    onClick={() => {
                      setMode('satellites_vs_debris');
                      void handleRunScreening({ mode: 'satellites_vs_debris' });
                    }}
                  >
                    Switch to Satellites vs debris
                  </Button>
                </div>
              ) : null}
            </div>
          ) : null}
        </section>

        {!latestScreening ? (
          <div className="glass-panel rounded-2xl flex flex-1 items-center justify-center px-6 py-24 text-center">
            <div className="max-w-lg space-y-4">
              <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl border border-[#0B1220]/16 bg-[#FFFFFF] text-[#0B1220]">
                <ShieldAlert className="h-6 w-6" aria-hidden="true" />
              </div>
              <h2 className="font-display text-2xl font-semibold text-[#0B1220]">No conjunction sweep executed yet</h2>
              <p className="text-base leading-relaxed text-[#3B4558]">
                Click Run screening above to populate the chronological close-approach timeline, interactive 3D encounter geometry, and risk breakdown.
              </p>
            </div>
          </div>
        ) : events.length === 0 ? (
          <div className="glass-panel rounded-2xl flex flex-1 items-center justify-center px-6 py-20 text-center text-base text-[#3B4558]">
            {summary?.completeness !== 'complete' ? (
              <div className="max-w-xl space-y-2">
                <p className="font-semibold text-[#946200]">
                  Screening returned 0 verified events with {summary?.completeness ?? 'partial'} coverage (
                  {summary?.fully_screened_pairs ?? 0}/{summary?.eligible_pairs ?? 0} pairs fully screened).
                </p>
                <p className="text-sm text-[#3B4558]">
                  Unexamined or unresolved pairs may still contain close approaches. {summary?.warnings?.[0] ?? ''}
                </p>
              </div>
            ) : (
              <>
                No predicted close approaches below <strong className="mx-1.5 text-[#0B1220]">{summary?.threshold_km} km</strong> within {summary?.horizon_hours} hours. Open Parameters to raise the threshold or horizon and run screening again.
              </>
            )}
          </div>
        ) : (
          <div className="flex-1 grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
            {/* Left 5-col Sticky 3D Encounter Scrubber & Risk Inspector */}
            <aside
              aria-label="Selected encounter geometry inspector"
              className="xl:col-span-5 glass-panel-dense rounded-2xl flex flex-col overflow-hidden xl:sticky xl:top-24 xl:max-h-[calc(100dvh-116px)] xl:overflow-y-auto scrollable-region"
            >
              <div className="px-5 py-4 border-b border-[#0B1220]/12 space-y-1.5">
                <div className="flex items-center justify-between gap-2 text-sm text-[#3B4558] tabular-nums">
                  <span className="inline-flex items-center gap-1.5 font-medium text-[#946200]">
                    <Crosshair className="h-4 w-4" aria-hidden="true" />
                    <span>Encounter geometry</span>
                  </span>
                  {inspectedEvent ? (
                    <span className="font-semibold text-[#0B1220]">
                      Miss {inspectedEvent.minimum_separation_km.toFixed(3)} km
                    </span>
                  ) : null}
                </div>
                <h2 className="font-display text-xl font-semibold text-[#0B1220]">
                  {inspectedEvent
                    ? `${inspectedEvent.object_a.object_name} vs ${inspectedEvent.object_b.object_name}`
                    : 'Encounter geometry'}
                </h2>
              </div>

              <div className="p-3 border-b border-[#0B1220]/12">
                <div className="relative flex min-h-[320px] rounded-2xl overflow-hidden bg-[#000000] isolate">
                  <GlobeErrorBoundary>
                    <CesiumGlobe
                      viewVariant="encounter"
                      encounterEvent={inspectedEvent}
                      encounterOffsetMinutes={approachOffsetMin}
                      trajectory={primaryEncounterTraj}
                      secondaryTrajectory={secondaryEncounterTraj}
                    />
                  </GlobeErrorBoundary>
                </div>
              </div>

              {inspectedEvent ? (
                <div className="border-b border-[#0B1220]/12 bg-[#FFFFFF]/65 px-5 py-4 space-y-2">
                  <div className="flex items-center justify-between text-base tabular-nums">
                    <label htmlFor="encounter-tca-scrubber" className="font-medium text-[#0B1220]">
                      Approach time relative to TCA
                    </label>
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-[#946200]">
                        {approachOffsetMin === 0
                          ? 'At TCA (0 min)'
                          : `${approachOffsetMin > 0 ? '+' : ''}${approachOffsetMin} min`}
                      </span>
                      {approachOffsetMin !== 0 ? (
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={() => setApproachOffsetMin(0)}
                          aria-label="Center at TCA"
                        >
                          <RotateCcw className="h-4 w-4" aria-hidden="true" />
                          <span>At TCA</span>
                        </Button>
                      ) : null}
                    </div>
                  </div>
                  <div className="min-h-12 flex items-center">
                    <input
                      id="encounter-tca-scrubber"
                      type="range"
                      min={-25}
                      max={25}
                      step={1}
                      value={approachOffsetMin}
                      onChange={(e) => setApproachOffsetMin(Number(e.target.value))}
                      className="w-full accent-[#0B1220] cursor-pointer"
                    />
                  </div>
                </div>
              ) : null}

              {inspectedEvent ? (
                <div className="p-5 md:p-6 space-y-6">
                  <div className="flex flex-wrap gap-2.5 border-b border-[#0B1220]/12 pb-5">
                    {isManeuverableEvent(inspectedEvent) ? (
                      <Button
                        size="sm"
                        variant="ink"
                        title="Open avoidance maneuver planner"
                        onClick={() => {
                          bindEvent(inspectedEvent);
                          setActiveTab('maneuvers');
                          window.scrollTo({ top: 0, behavior: 'smooth' });
                        }}
                      >
                        {summary?.completeness === 'complete' ? 'Plan maneuver' : 'Review incomplete screening'}
                      </Button>
                    ) : (
                      <>
                        <Button
                          size="sm"
                          variant="ink"
                          disabled
                          title="Debris-on-debris pairs cannot perform thruster avoidance burns"
                        >
                          Passive (debris pair)
                        </Button>
                        {firstManeuverable ? (
                          <Button
                            size="sm"
                            variant="default"
                            onClick={() => {
                              setInspectedEventId(firstManeuverable.event_id);
                              setApproachOffsetMin(0);
                            }}
                          >
                            Jump to spacecraft pair
                          </Button>
                        ) : (
                          <Button
                            size="sm"
                            variant="default"
                            disabled={isRunning}
                            onClick={() => {
                              setMode('satellites_vs_debris');
                              void handleRunScreening({ mode: 'satellites_vs_debris' });
                            }}
                          >
                            Screen satellites vs debris
                          </Button>
                        )}
                      </>
                    )}
                    <Button
                      size="sm"
                      variant="default"
                      onClick={() => {
                        bindEvent(inspectedEvent);
                        setActiveTab('earth-orbit');
                        triggerFlyTo();
                      }}
                    >
                      Inspect in Orbital Picture
                    </Button>
                    <Button
                      size="sm"
                      variant="default"
                      onClick={() => {
                        bindEvent(inspectedEvent);
                        const primaryObj =
                          inspectedEvent.object_a.category !== 'debris'
                            ? inspectedEvent.object_a
                            : inspectedEvent.object_b;
                        const secondaryObj =
                          primaryObj === inspectedEvent.object_a
                            ? inspectedEvent.object_b
                            : inspectedEvent.object_a;
                        setSimulationSourceContext({
                          eventId: inspectedEvent.event_id,
                          datasetId: inspectedEvent.dataset_id ?? null,
                          jobId: lastCompletedJobId,
                          primaryNoradId: primaryObj.norad_cat_id,
                          primaryName: primaryObj.object_name,
                          secondaryNoradId: secondaryObj.norad_cat_id,
                          secondaryName: secondaryObj.object_name,
                          tcaUtc: inspectedEvent.tca_utc,
                          minimumSeparationKm: inspectedEvent.minimum_separation_km,
                        });
                        setActiveTab('simulation-lab');
                        window.scrollTo({ top: 0, behavior: 'smooth' });
                      }}
                    >
                      Simulate Encounter
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => {
                        bindEvent(inspectedEvent);
                        setActiveTab('flight-director');
                        window.scrollTo({ top: 0, behavior: 'smooth' });
                      }}
                    >
                      Ask Kessler Intelligence
                    </Button>
                  </div>

                  {/* Risk section ordered before kinematics detail */}
                  {inspectedRisk ? (
                    <div className="space-y-4 border-b border-[#0B1220]/12 pb-5">
                      <div className="flex flex-wrap items-center justify-between gap-3">
                        <RiskRadialDial
                          score={inspectedRisk.risk_score}
                          classification={inspectedRisk.risk_classification}
                        />
                        <Badge tone={riskTone(inspectedRisk.risk_classification)}>
                          <RiskGlyph level={inspectedRisk.risk_classification} />
                          <span>{inspectedRisk.risk_classification} ({inspectedRisk.risk_score.toFixed(1)})</span>
                        </Badge>
                      </div>

                      <div className="h-36 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={contributionData} layout="vertical" margin={{ top: 0, right: 16, left: 10, bottom: 0 }}>
                            <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 14, fill: DAYLIGHT.secondary }} axisLine={false} tickLine={false} />
                            <YAxis type="category" dataKey="axis" width={96} tick={{ fontSize: 14, fill: DAYLIGHT.text }} axisLine={false} tickLine={false} />
                            <Tooltip
                              contentStyle={{
                                backgroundColor: DAYLIGHT.surface,
                                borderColor: 'rgba(11, 18, 32, 0.2)',
                                borderRadius: '10px',
                                fontSize: '14px',
                                color: DAYLIGHT.text,
                              }}
                              formatter={(val) => [`${val}`, 'Component score']}
                            />
                            <Bar dataKey="score" fill={DAYLIGHT.cobalt} barSize={14} radius={[0, 6, 6, 0]} isAnimationActive={false} />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>

                      <div className="border-l-2 border-l-[#0B1220] pl-4 text-sm space-y-1.5">
                        <div className="font-semibold text-[#0B1220]">{inspectedRisk.recommended_action.action_code}</div>
                        <p className="text-[#3B4558] leading-relaxed">{inspectedRisk.recommended_action.summary}</p>
                        <div className="text-sm text-[#3B4558]">
                          Data confidence <strong className="text-[#0B1220]">{inspectedRisk.data_confidence.confidence_level}</strong>: {inspectedRisk.data_confidence.confidence_note}
                        </div>
                      </div>
                    </div>
                  ) : null}

                  <div className="space-y-4 text-sm tabular-nums">
                    <div className="grid grid-cols-2 divide-x divide-[#0B1220]/12 border-b border-[#0B1220]/12 pb-4">
                      <div className="pr-3 space-y-1">
                        <div className="font-semibold text-[#0B1220] truncate">{inspectedEvent.object_a.object_name}</div>
                        <div className="font-medium text-[#2F4BC0] flex justify-between gap-2">
                          <span>NORAD {inspectedEvent.object_a.norad_cat_id}</span>
                          <span>{formatCategoryLabel(inspectedEvent.object_a.category)}</span>
                        </div>
                        <div className="text-[#3B4558]">
                          {inspectedEvent.object_a.velocity_gcrs_km_s.speed_km_s.toFixed(2)} km/s ({inspectedEvent.object_a.freshness})
                        </div>
                      </div>
                      <div className="pl-3 space-y-1">
                        <div className="font-semibold text-[#0B1220] truncate">{inspectedEvent.object_b.object_name}</div>
                        <div className="font-medium text-[#C81E4B] flex justify-between gap-2">
                          <span>NORAD {inspectedEvent.object_b.norad_cat_id}</span>
                          <span>{formatCategoryLabel(inspectedEvent.object_b.category)}</span>
                        </div>
                        <div className="text-[#3B4558]">
                          {inspectedEvent.object_b.velocity_gcrs_km_s.speed_km_s.toFixed(2)} km/s ({inspectedEvent.object_b.freshness})
                        </div>
                      </div>
                    </div>

                    <dl className="space-y-2.5 text-sm">
                      <div className="flex justify-between gap-2">
                        <dt className="text-[#3B4558]">TCA (UTC)</dt>
                        <dd className="font-medium text-[#0B1220]">{formatUtcTimestamp(inspectedEvent.tca_utc)}</dd>
                      </div>
                      <div className="flex justify-between gap-2">
                        <dt className="text-[#3B4558]">Closing speed</dt>
                        <dd className="font-medium text-[#0B1220]">{inspectedEvent.relative_speed_km_s.toFixed(2)} km/s</dd>
                      </div>
                      <div className="flex justify-between gap-2">
                        <dt className="text-[#3B4558]">Relative Δr (GCRS)</dt>
                        <dd className="font-data-mono text-[#0B1220]">
                          [{inspectedEvent.relative_position_gcrs_km.x_km.toFixed(2)}, {inspectedEvent.relative_position_gcrs_km.y_km.toFixed(2)}, {inspectedEvent.relative_position_gcrs_km.z_km.toFixed(2)}] km
                        </dd>
                      </div>
                      <div className="flex justify-between gap-2">
                        <dt className="text-[#3B4558]">Relative Δv (GCRS)</dt>
                        <dd className="font-data-mono text-[#0B1220]">
                          [{inspectedEvent.relative_velocity_gcrs_km_s.vx_km_s.toFixed(2)}, {inspectedEvent.relative_velocity_gcrs_km_s.vy_km_s.toFixed(2)}, {inspectedEvent.relative_velocity_gcrs_km_s.vz_km_s.toFixed(2)}] km/s
                        </dd>
                      </div>
                      <div className="flex justify-between gap-2">
                        <dt className="text-[#3B4558]">TCA tolerance</dt>
                        <dd className="font-medium text-[#0B1220]">
                          {inspectedEvent.achieved_tolerance_seconds !== null
                            ? `±${inspectedEvent.achieved_tolerance_seconds.toFixed(3)} s`
                            : 'N/A'}
                        </dd>
                      </div>
                      <div className="flex justify-between gap-2">
                        <dt className="text-[#3B4558]">Probability of collision</dt>
                        <dd className="font-medium text-[#3B4558]">Unavailable (GP omits covariance)</dd>
                      </div>
                    </dl>
                  </div>
                </div>
              ) : null}
            </aside>

            {/* Right 7-col Chronological Timeline & Ranked Event Queue (Risk, Time to approach, Miss, Detail) */}
            <div className="xl:col-span-7 flex flex-col gap-6 min-w-0">
              <section className="glass-panel rounded-2xl p-6 space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <h2 className="font-display text-xl font-semibold text-[#0B1220]">
                      Close-approach timeline
                    </h2>
                    <p className="text-base text-[#3B4558]">
                      Hours relative to reference time versus miss distance (km). Click any marker to inspect.
                    </p>
                  </div>
                  <div className="flex items-center gap-6">
                    <MetricReadout label="High / Critical" value={tierCounts.highCrit} accent="rose" />
                    <MetricReadout label="Moderate" value={tierCounts.moderate} accent="amber" />
                    <MetricReadout label="Low" value={tierCounts.low} accent="periwinkle" />
                  </div>
                </div>

                <div className="h-60 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart margin={{ top: 10, right: 20, left: 0, bottom: 8 }}>
                      <CartesianGrid stroke="rgba(11, 18, 32, 0.1)" strokeDasharray="3 3" />
                      <XAxis
                        type="number"
                        dataKey="hoursToTca"
                        name="Time to TCA"
                        unit=" h"
                        tick={{ fontSize: 14, fill: DAYLIGHT.secondary }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <YAxis
                        type="number"
                        dataKey="missKm"
                        name="Min Miss"
                        unit=" km"
                        tick={{ fontSize: 14, fill: DAYLIGHT.secondary }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <ReferenceLine
                        y={summary?.threshold_km ?? thresholdKm}
                        stroke="rgba(148, 98, 0, 0.55)"
                        strokeDasharray="4 4"
                        label={{ value: `${summary?.threshold_km ?? thresholdKm} km threshold`, position: 'insideTopRight', fill: DAYLIGHT.gold, fontSize: 14 }}
                      />
                      <ZAxis range={[70, 150]} />
                      <Tooltip
                        cursor={{ strokeDasharray: '3 3' }}
                        content={({ payload }) => {
                          const pt = payload?.[0]?.payload as (typeof timelineScatterData)[number] | undefined;
                          if (!pt) return null;
                          return (
                            <div className="glass-popover rounded-xl px-4 py-2.5 text-sm text-[#0B1220]">
                              <div className="font-semibold">{pt.pairLabel}</div>
                              <div className="mt-1 text-sm text-[#3B4558] flex gap-4 tabular-nums">
                                <span>{pt.missKm} km</span>
                                <span>{pt.hoursToTca >= 0 ? `In ${pt.hoursToTca} h` : `${Math.abs(pt.hoursToTca)} h ago`}</span>
                                <span>{pt.relSpeed} km/s</span>
                              </div>
                            </div>
                          );
                        }}
                      />
                      <Scatter
                        data={timelineScatterData}
                        className="cursor-pointer"
                        onClick={(pointData) => {
                          const eventId = (pointData as unknown as { payload?: { eventId?: string } })?.payload?.eventId;
                          if (eventId) {
                            setInspectedEventId(eventId);
                            setApproachOffsetMin(0);
                          }
                        }}
                      >
                        {timelineScatterData.map((pt) => (
                          <Cell
                            key={pt.eventId}
                            fill={riskColorHex(pt.riskLevel)}
                            stroke={pt.eventId === inspectedEvent?.event_id ? DAYLIGHT.text : '#FFFFFF'}
                            strokeWidth={pt.eventId === inspectedEvent?.event_id ? 2.5 : 1}
                          />
                        ))}
                      </Scatter>
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </section>

              <section className="glass-panel-dense rounded-2xl p-6 space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div
                    role="group"
                    aria-label="Filter by risk level"
                    className="inline-flex flex-wrap rounded-2xl bg-[#FFFFFF]/80 border border-[#0B1220]/14 p-1 gap-1"
                  >
                    {(
                      [
                        ['ALL', `All (${events.length})`],
                        ['HIGH_CRIT', 'High / Critical'],
                        ['MODERATE', 'Moderate'],
                        ['LOW', 'Low'],
                      ] as Array<[RiskFilter, string]>
                    ).map(([key, label]) => (
                      <button
                        key={key}
                        type="button"
                        aria-pressed={riskFilter === key}
                        onClick={() => setRiskFilter(key)}
                        className={cn(
                          'glass-control-item min-h-12 h-12 px-4 text-base rounded-[14px] cursor-pointer',
                          riskFilter === key ? 'glass-active-pill text-[#0B1220] font-semibold' : 'text-[#3B4558] hover:text-[#0B1220]',
                        )}
                      >
                        {label}
                      </button>
                    ))}
                  </div>

                  <div className="flex flex-wrap items-center gap-2.5">
                    <button
                      type="button"
                      aria-pressed={maneuverableOnly}
                      onClick={() => setManeuverableOnly((v) => !v)}
                      className={cn(
                        'glass-control-item min-h-12 h-12 px-4 text-base rounded-[14px] border border-[#0B1220]/14 cursor-pointer',
                        maneuverableOnly ? 'glass-active-pill text-[#0B1220] font-semibold' : 'bg-[#FFFFFF]/80 text-[#3B4558] hover:text-[#0B1220]',
                      )}
                    >
                      With spacecraft ({maneuverableEvents.length})
                    </button>

                    <Select
                      aria-label="Sort conjunction events"
                      value={sortBy}
                      onChange={(e) => setSortBy(e.target.value as SortKey)}
                      className="text-base"
                    >
                      <option value="risk">Order: Risk score</option>
                      <option value="tca">Order: Time to closest approach</option>
                      <option value="miss">Order: Miss distance</option>
                      <option value="speed">Order: Closing velocity</option>
                    </Select>
                  </div>
                </div>

                {events.length > 0 && maneuverableEvents.length === 0 ? (
                  <div
                    role="status"
                    className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#946200]/25 bg-[#FEF7E6] px-4 py-3 text-sm text-[#946200]"
                  >
                    <span>
                      All {events.length} returned pairs are debris-on-debris (passive). Switch mode to screen maneuverable spacecraft pairs.
                    </span>
                    <Button
                      size="sm"
                      variant="ink"
                      disabled={isRunning}
                      onClick={() => {
                        setMode('satellites_vs_debris');
                        void handleRunScreening({ mode: 'satellites_vs_debris' });
                      }}
                    >
                      Screen satellites vs debris
                    </Button>
                  </div>
                ) : null}

                {/* Ordered columns: Risk -> Time to approach -> Miss distance -> Pair detail */}
                <div
                  role="region"
                  aria-label="Conjunction screening results"
                  tabIndex={0}
                  className="scrollable-region overflow-x-auto max-h-[560px] border-t border-[#0B1220]/14"
                >
                  <table className="w-full border-collapse text-left text-base">
                    <thead className="sticky top-0 z-10 border-b border-[#0B1220]/14 bg-[#F3F5F9] text-sm font-semibold text-[#3B4558]">
                      <tr>
                        <th scope="col" className="py-3.5 pr-4">Risk</th>
                        <th scope="col" className="px-4 py-3.5">Time to approach</th>
                        <th scope="col" className="px-4 py-3.5">Miss distance</th>
                        <th scope="col" className="py-3.5 pl-4">Pair detail and action</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#0B1220]/10">
                      {filteredAndSortedEvents.length === 0 ? (
                        <tr>
                          <td colSpan={4} className="py-8 text-center text-base text-[#3B4558]">
                            <div className="inline-flex flex-wrap items-center justify-center gap-3">
                              <span>No events match the active filters.</span>
                              <Button
                                size="sm"
                                variant="default"
                                onClick={() => {
                                  setRiskFilter('ALL');
                                  setManeuverableOnly(false);
                                }}
                              >
                                Reset filters
                              </Button>
                            </div>
                          </td>
                        </tr>
                      ) : filteredAndSortedEvents.slice(0, visibleRowLimit).map((ev) => {
                        const risk = latestRiskByEventId[ev.event_id];
                        const isSelected = inspectedEvent?.event_id === ev.event_id;
                        return (
                          <tr
                            key={ev.event_id}
                            onClick={() => {
                              setInspectedEventId(ev.event_id);
                              setApproachOffsetMin(0);
                            }}
                            className={cn(
                              'telemetry-row cursor-pointer border-l-4 transition-colors',
                              isSelected ? 'bg-[#FFFFFF] border-l-[#0B1220]' : 'border-l-transparent',
                            )}
                          >
                            <td className="py-4 pl-3 pr-4 align-top">
                              {risk ? (
                                <div className="space-y-2">
                                  <Badge tone={riskTone(risk.risk_classification)}>
                                    <RiskGlyph level={risk.risk_classification} />
                                    <span>{risk.risk_classification} ({risk.risk_score.toFixed(0)})</span>
                                  </Badge>
                                  <div className="h-1.5 w-28 overflow-hidden rounded-full bg-[#0B1220]/10">
                                    <div
                                      className={`h-full ${riskBarColor(risk.risk_classification)}`}
                                      style={{ width: `${Math.min(100, Math.max(8, risk.risk_score))}%` }}
                                    />
                                  </div>
                                </div>
                              ) : (
                                <Button
                                  size="sm"
                                  variant="default"
                                  disabled={isAssessingRisk}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    void handleAssessSingle(ev.event_id);
                                  }}
                                >
                                  Assess risk
                                </Button>
                              )}
                            </td>

                            <td className="px-4 py-4 align-top tabular-nums">
                              <div className="font-semibold text-[#0B1220]">
                                {formatCountdown(ev.time_until_tca_seconds, ev.has_passed)}
                              </div>
                              <div className="mt-1 text-sm text-[#3B4558]">
                                {formatUtcTimestamp(ev.tca_utc)}
                              </div>
                            </td>

                            <td className="px-4 py-4 align-top tabular-nums font-semibold text-lg text-[#946200]">
                              {ev.minimum_separation_km.toFixed(3)} km
                            </td>

                            <td className="py-4 pl-4 align-top">
                              <div className="flex flex-wrap items-start justify-between gap-3">
                                <div>
                                  <div className="font-semibold text-[#0B1220]">
                                    {ev.object_a.object_name} <span className="font-normal text-[#3B4558]">vs</span> {ev.object_b.object_name}
                                  </div>
                                  <div className="mt-1 flex flex-wrap gap-4 text-sm text-[#3B4558] tabular-nums">
                                    <span>NORAD {ev.object_a.norad_cat_id} / {ev.object_b.norad_cat_id}</span>
                                    <span>{ev.relative_speed_km_s.toFixed(2)} km/s</span>
                                  </div>
                                </div>

                                <div className="flex flex-wrap items-center gap-1.5">
                                  <Button
                                    size="sm"
                                    variant="default"
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      bindEvent(ev);
                                      const primaryObj =
                                        ev.object_a.category !== 'debris'
                                          ? ev.object_a
                                          : ev.object_b;
                                      const secondaryObj =
                                        primaryObj === ev.object_a ? ev.object_b : ev.object_a;
                                      setSimulationSourceContext({
                                        eventId: ev.event_id,
                                        datasetId: ev.dataset_id ?? null,
                                        jobId: lastCompletedJobId,
                                        primaryNoradId: primaryObj.norad_cat_id,
                                        primaryName: primaryObj.object_name,
                                        secondaryNoradId: secondaryObj.norad_cat_id,
                                        secondaryName: secondaryObj.object_name,
                                        tcaUtc: ev.tca_utc,
                                        minimumSeparationKm: ev.minimum_separation_km,
                                      });
                                      setActiveTab('simulation-lab');
                                      window.scrollTo({ top: 0, behavior: 'smooth' });
                                    }}
                                  >
                                    Simulate Encounter
                                  </Button>
                                  {isManeuverableEvent(ev) ? (
                                    <Button
                                      size="sm"
                                      variant="ghost"
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        bindEvent(ev);
                                        setActiveTab('maneuvers');
                                        window.scrollTo({ top: 0, behavior: 'smooth' });
                                      }}
                                    >
                                      {summary?.completeness === 'complete' ? 'Plan maneuver' : 'Review incomplete screening'}
                                    </Button>
                                  ) : (
                                    <span
                                      className="inline-block px-2 py-2 text-sm text-[#3B4558]"
                                      title="Debris-on-debris pairs cannot perform thruster avoidance burns"
                                    >
                                      Passive pair
                                    </span>
                                  )}
                                </div>
                              </div>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                  {filteredAndSortedEvents.length > visibleRowLimit ? (
                    <div className="flex items-center justify-between gap-3 border-t border-[#0B1220]/12 bg-[#F3F5F9]/70 px-4 py-3 text-sm text-[#3B4558]">
                      <span>
                        Showing {visibleRowLimit} of {filteredAndSortedEvents.length} events
                      </span>
                      <Button
                        size="sm"
                        variant="default"
                        onClick={() => setVisibleRowLimit((n) => n + INITIAL_VISIBLE_ROWS)}
                      >
                        Load {Math.min(INITIAL_VISIBLE_ROWS, filteredAndSortedEvents.length - visibleRowLimit)} more
                      </Button>
                    </div>
                  ) : null}
                </div>
              </section>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
