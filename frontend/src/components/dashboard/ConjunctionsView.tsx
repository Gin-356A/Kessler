import { useMemo, useState } from 'react';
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
import { assessConjunctionRisk, fetchCollisionScreen } from '@/api/endpoints';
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
  ConjunctionEvent,
  ConjunctionRiskAssessment,
  RiskLevel,
  SatelliteRecord,
  ScreeningMode,
} from '@/types/api';

type RiskFilter = 'ALL' | 'HIGH_CRIT' | 'MODERATE' | 'LOW';
type SortKey = 'risk' | 'tca' | 'miss' | 'speed';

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
  } = useMissionControl();

  const [mode, setMode] = useState<ScreeningMode>('satellites_vs_debris');
  const [targetNoradInput, setTargetNoradInput] = useState<string>(() =>
    selectedNoradId ? String(selectedNoradId) : '25544',
  );
  const [horizonHoursInput, setHorizonHoursInput] = useState<string>('24');
  const [thresholdKmInput, setThresholdKmInput] = useState<string>('25');
  const [coarseStepSeconds, setCoarseStepSeconds] = useState<number>(60);
  const [showParameters, setShowParameters] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [isAssessingRisk, setIsAssessingRisk] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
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
    return Math.min(72, Math.max(1, Math.round(n)));
  }, [horizonHoursInput]);

  const thresholdKm = useMemo(() => {
    const n = Number(thresholdKmInput);
    if (!Number.isFinite(n) || thresholdKmInput.trim() === '') return 25;
    return Math.min(100, Math.max(0.1, n));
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

  const handleRunScreening = async (override?: { mode?: ScreeningMode; coarseStepSeconds?: number }) => {
    const effectiveMode = override?.mode ?? mode;
    const effectiveStep = override?.coarseStepSeconds ?? coarseStepSeconds;
    setErrorMsg(null);
    setWorkloadRecoverable(null);
    const parsedTarget = Number.parseInt(targetNoradInput, 10);
    if (effectiveMode === 'single_vs_all' && (!Number.isFinite(parsedTarget) || parsedTarget <= 0)) {
      setErrorMsg('Enter a valid positive Target NORAD ID for Single vs all screening.');
      setShowParameters(true);
      return;
    }

    setIsRunning(true);
    try {
      const startIso =
        clockMode === 'realtime'
          ? realtimeAnchorMs !== null
            ? new Date().toISOString()
            : undefined
          : backendReferenceTimeMs
            ? new Date(backendReferenceTimeMs).toISOString()
            : undefined;
      const res = await fetchCollisionScreen({
        mode: effectiveMode,
        startTime: startIso,
        horizonHours,
        thresholdKm,
        coarseStepSeconds: effectiveStep,
        targetNoradId: effectiveMode === 'single_vs_all' ? parsedTarget : undefined,
        limit: effectiveMode === 'all_pairs' ? 1000 : 250,
      });
      setLatestScreening(res);
      setDatasetIdentity(res.summary.dataset_id);
      setManeuverableOnly(false);
      const firstMan = res.events.find(isManeuverableEvent);
      setInspectedEventId(firstMan?.event_id ?? res.events[0]?.event_id ?? null);

      if (res.events.length > 0) {
        setIsAssessingRisk(true);
        try {
          const allIds = [
            ...res.events.filter(isManeuverableEvent),
            ...res.events.filter((e) => !isManeuverableEvent(e)),
          ].map((e) => e.event_id);
          for (let i = 0; i < allIds.length; i += 100) {
            const batchIds = allIds.slice(i, i + 100);
            try {
              const riskRes = await assessConjunctionRisk({
                conjunctionEventIds: batchIds,
                referenceTimeUtc: res.summary.evaluation_reference_time_utc,
              });
              mergeRiskAssessments(riskRes.assessments);
            } catch {
              // Skip any chunk whose events fell out of server evidence capacity
            }
          }
        } finally {
          setIsAssessingRisk(false);
        }
      }
    } catch (err) {
      if (err instanceof KesslerApiError) {
        if (err.status === 422 && effectiveMode === 'all_pairs') {
          setWorkloadRecoverable(effectiveStep < 120 ? 'step_120' : 'satellites_vs_debris');
        }
        setErrorMsg(
          err.isRateLimited
            ? `Screening capacity busy (HTTP 429). Wait ${err.retryAfterSeconds ?? 5}s before re-running.`
            : `${err.detail} Open Parameters to adjust inputs and try again.`,
        );
      } else {
        setErrorMsg(err instanceof Error ? err.message : 'Conjunction screening failed. Check backend connectivity.');
      }
    } finally {
      setIsRunning(false);
    }
  };

  const handleAssessSingle = async (eventId: string) => {
    setIsAssessingRisk(true);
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
      setIsAssessingRisk(false);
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
                <span>{isRunning ? 'Screening...' : 'Run screening'}</span>
              </Button>
            </div>
          </div>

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
                  Horizon (hours)
                </label>
                <Input
                  id="screen-horizon"
                  type="number"
                  min={1}
                  max={72}
                  step={1}
                  value={horizonHoursInput}
                  onChange={(e) => setHorizonHoursInput(e.target.value)}
                  onBlur={() => setHorizonHoursInput(String(horizonHours))}
                />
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
                  onBlur={() => setThresholdKmInput(String(thresholdKm))}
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

          {summary ? (
            <div className="flex flex-wrap items-center gap-2.5 text-sm">
              <Badge tone={summary.completeness === 'complete' ? 'mint' : 'amber'}>
                Screening {summary.completeness} ({summary.fully_screened_pairs}/{summary.eligible_pairs} pairs)
              </Badge>
              {events.length > 0 ? (
                <Badge tone={maneuverableEvents.length > 0 ? 'mint' : 'amber'}>
                  {maneuverableEvents.length} maneuverable
                </Badge>
              ) : null}
              {summary.is_truncated ? <Badge tone="amber">Output truncated</Badge> : null}
              <Badge tone="neutral">Dataset {summary.dataset_id.slice(0, 8)}</Badge>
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
            No predicted close approaches below <strong className="mx-1.5 text-[#0B1220]">{summary?.threshold_km} km</strong> within {summary?.horizon_hours} hours. Open Parameters to raise the threshold or horizon and run screening again.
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
                        Plan maneuver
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
                            Jump to maneuverable pair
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
                      variant="ghost"
                      onClick={() => {
                        bindEvent(inspectedEvent);
                        setActiveTab('flight-director');
                        window.scrollTo({ top: 0, behavior: 'smooth' });
                      }}
                    >
                      Ask Flight Director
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
                        y={thresholdKm}
                        stroke="rgba(148, 98, 0, 0.55)"
                        strokeDasharray="4 4"
                        label={{ value: `${thresholdKm} km threshold`, position: 'insideTopRight', fill: DAYLIGHT.gold, fontSize: 14 }}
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
                      Maneuverable ({maneuverableEvents.length})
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
                      ) : filteredAndSortedEvents.map((ev) => {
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
                                    Plan maneuver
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
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </section>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
