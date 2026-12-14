import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Bot,
  Clock,
  Globe2,
  Info,
  Orbit,
  Play,
  RefreshCw,
  SlidersHorizontal,
} from 'lucide-react';
import {
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import { KesslerApiError } from '@/api/client';
import {
  assessManeuver,
  fetchManeuverResult,
  fetchCollisionScreen,
  optimizeManeuver,
  simulateManeuver,
} from '@/api/endpoints';
import { useOptionalTrajectory } from '@/api/useOptionalTrajectory';
import { CesiumGlobe } from '@/components/globe/CesiumGlobe';
import { GlobeErrorBoundary } from '@/components/globe/GlobeErrorBoundary';
import { RtnVectorCompass } from '@/components/telemetry/OrbitalInstruments';
import { PageOrbitalBackdrop } from '@/components/ui/PageOrbitalBackdrop';
import {
  Badge,
  Button,
  Input,
  MetricReadout,
  Select,
} from '@/components/ui/primitives';
import { DAYLIGHT } from '@/lib/airglow';
import {
  computeOsculatingElementsFromGcrs,
  formatCategoryLabel,
  formatUtcTimestamp,
} from '@/lib/coordinates';
import { cn } from '@/lib/utils';
import { useMissionControl } from '@/state/missionControlContext';
import type { ConjunctionEvent } from '@/types/api';

import { presets, suggestions, toUtcIsoOffset, type Change } from '@/lib/maneuverSearch';

export function ManeuversView() {
  const {
    latestScreening,
    setLatestScreening,
    setDatasetIdentity,
    clockMode,
    realtimeAnchorMs,
    backendReferenceTimeMs,
    conjunctionContext,
    setConjunctionContext,
    setActiveTab,
    setManeuverLink,
    latestManeuverAssessment: storedManeuverAssessment,
    setLatestManeuverAssessment,
    latestManeuverSimulation: storedManeuverSimulation,
    setLatestManeuverSimulation,
    latestOptimization: storedOptimization,
    setLatestOptimization,
  } = useMissionControl();

  const events = latestScreening?.events ?? [];
  const firstManeuverableEvent = events.find(
    (e) => e.object_a.category !== 'debris' || e.object_b.category !== 'debris',
  );
  const activeEvent: ConjunctionEvent | undefined =
    conjunctionContext.eventId
      ? events.find((e) => e.event_id === conjunctionContext.eventId &&
          e.dataset_id === conjunctionContext.datasetId && e.dataset_id === latestScreening?.summary.dataset_id)
      : firstManeuverableEvent ?? events[0];

  const nonDebrisCandidates = activeEvent
    ? [activeEvent.object_a, activeEvent.object_b].filter((o) => o.category !== 'debris')
    : [];

  const [targetNoradId, setTargetNoradId] = useState<number | null>(
    conjunctionContext.primaryNoradId ?? nonDebrisCandidates[0]?.norad_cat_id ?? null,
  );
  const selection = useRef(0);
  useEffect(() => {
    const generation = ++selection.current;
    return () => { if (selection.current === generation) selection.current++; };
  }, [latestScreening, activeEvent?.event_id, targetNoradId]);
  const latestManeuverAssessment = storedManeuverAssessment?.dataset_id === activeEvent?.dataset_id && storedManeuverAssessment?.conjunction_event_id === activeEvent?.event_id &&
    (!storedManeuverAssessment?.search_evidence || storedManeuverAssessment.search_evidence.requested.target_norad_id === targetNoradId)
    ? storedManeuverAssessment : null;
  const latestOptimization = storedOptimization?.dataset_id === activeEvent?.dataset_id && storedOptimization?.search_evidence?.requested.conjunction_event_id === activeEvent?.event_id &&
    storedOptimization?.search_evidence?.requested.target_norad_id === targetNoradId ? storedOptimization : null;
  const latestManeuverSimulation = storedManeuverSimulation?.dataset_id === activeEvent?.dataset_id && storedManeuverSimulation?.conjunction_event_id === activeEvent?.event_id &&
    storedManeuverSimulation?.target_norad_id === targetNoradId ? storedManeuverSimulation : null;
  const result = latestOptimization ?? latestManeuverAssessment;
  const evidence = result?.search_evidence;
  const requested = evidence?.requested;
  const status = latestOptimization?.status ?? latestManeuverAssessment?.optimization_status ?? '';
  const changes = evidence && activeEvent ? suggestions(evidence, activeEvent.tca_utc, status, Date.now()) : [];
  const [burnStartIso, setBurnStartIso] = useState<string>('');
  const [burnEndIso, setBurnEndIso] = useState<string>('');
  const [minDvInput, setMinDvInput] = useState<string>('0.05');
  const [maxDvInput, setMaxDvInput] = useState<string>('2');
  const [targetSepKmInput, setTargetSepKmInput] = useState<string>('25');
  const [evalHorizonHoursInput, setEvalHorizonHoursInput] = useState<string>('4');
  const [searchProfile, setSearchProfile] = useState<'default' | 'extended'>('default');
  const [dynamicsModel, setDynamicsModel] = useState<'central_plus_j2' | 'central_gravity'>('central_plus_j2');
  const [maxCandidatesInput, setMaxCandidatesInput] = useState<string>('8');

  const [simRadialInput, setSimRadialInput] = useState<string>('0');
  const [simAlongTrackInput, setSimAlongTrackInput] = useState<string>('0.5');
  const [simCrossTrackInput, setSimCrossTrackInput] = useState<string>('0');

  const parseNum = (raw: string, fallback: number, min: number, max: number) => {
    const n = Number(raw);
    if (!Number.isFinite(n) || raw.trim() === '') return fallback;
    return Math.min(max, Math.max(min, n));
  };

  const minDv = Number(minDvInput);
  const maxDv = Number(maxDvInput);
  const targetSepKm = Number(targetSepKmInput);
  const evalHorizonHours = Number(evalHorizonHoursInput);
  const maxCandidates = Number(maxCandidatesInput);
  const simRadial = useMemo(() => parseNum(simRadialInput, 0, -100, 100), [simRadialInput]);
  const simAlongTrack = useMemo(() => parseNum(simAlongTrackInput, 0.5, -100, 100), [simAlongTrackInput]);
  const simCrossTrack = useMemo(() => parseNum(simCrossTrackInput, 0, -100, 100), [simCrossTrackInput]);

  const [isAssessing, setIsAssessing] = useState(false);
  const [isOptimizing, setIsOptimizing] = useState(false);
  const [isSimulating, setIsSimulating] = useState(false);
  const busy = isAssessing || isOptimizing || isSimulating;
  const running = useRef(false);
  const [isCheckingExpiry, setIsCheckingExpiry] = useState(false);
  const [isRescreeningSpacecraft, setIsRescreeningSpacecraft] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [expiredResultNotice, setExpiredResultNotice] = useState<string | null>(null);
  const [secondaryFilter, setSecondaryFilter] = useState<'all' | 'conflicts'>('all');
  const [showEnvelopeNotice, setShowEnvelopeNotice] = useState(false);

  useEffect(() => {
    setExpiredResultNotice(null);
    setErrorMsg(null);
    setPreviewError(null);
    if (!activeEvent) return;
    const validTarget =
      [activeEvent.object_a, activeEvent.object_b].find(
        (o) => o.norad_cat_id === targetNoradId && o.category !== 'debris',
      ) ?? nonDebrisCandidates[0];
    if (validTarget) {
      if (validTarget.norad_cat_id !== targetNoradId) {
        setTargetNoradId(validTarget.norad_cat_id);
      }
    } else if (targetNoradId !== null) {
      setTargetNoradId(null);
    }
    setBurnStartIso(toUtcIsoOffset(activeEvent.tca_utc, 75));
    setBurnEndIso(toUtcIsoOffset(activeEvent.tca_utc, 15));
    setTargetSepKmInput(String(Math.max(15, Number((activeEvent.minimum_separation_km + 5).toFixed(1)))));
  }, [activeEvent?.event_id]);

  const secondaryObj = activeEvent
    ? activeEvent.object_a.norad_cat_id === targetNoradId
      ? activeEvent.object_b
      : activeEvent.object_a
    : undefined;

  const simulatedHours = latestManeuverSimulation
    ? (Date.parse(latestManeuverSimulation.simulation_end_utc) - Date.parse(latestManeuverSimulation.maneuver_time_utc)) / 3600000
    : 0;
  const secondaryTraj = useOptionalTrajectory({
    noradId: secondaryObj?.norad_cat_id ?? null,
    startTime: latestManeuverSimulation?.maneuver_time_utc ?? null,
    durationHours: Math.min(24, Math.max(2, Math.ceil(simulatedHours))),
    stepSeconds: 60,
    enabled: Boolean(secondaryObj && latestManeuverSimulation),
  });

  const applyBurnPreset = (startMinBefore: number, endMinBefore: number) => {
    if (!activeEvent) return;
    setBurnStartIso(toUtcIsoOffset(activeEvent.tca_utc, startMinBefore));
    setBurnEndIso(toUtcIsoOffset(activeEvent.tca_utc, endMinBefore));
    if (startMinBefore >= 360) {
      setEvalHorizonHoursInput(String(Math.max(evalHorizonHours || 0, startMinBefore / 60 + 2)));
    }
  };

  const previewSimulation = async (
    eventId: string,
    noradId: number,
    burnIso: string,
    horizonH: number,
    dv: { radial_m_s: number; along_track_m_s: number; cross_track_m_s: number },
  ) => {
    const generation = selection.current;
    try {
      const sim = await simulateManeuver({
        conjunction_event_id: eventId, dataset_id: activeEvent?.dataset_id,
        target_norad_id: noradId,
        maneuver_time_utc: burnIso,
        horizon_hours: horizonH,
        // Candidate summaries include GCRS as well. The simulator accepts one frame.
        delta_v: {
          radial_m_s: dv.radial_m_s,
          along_track_m_s: dv.along_track_m_s,
          cross_track_m_s: dv.cross_track_m_s,
        },
        dynamics_model: dynamicsModel,
        evaluation_reference_time_utc: latestScreening?.summary.evaluation_reference_time_utc ?? null,
        output_step_seconds: 60,
      });
      if (generation !== selection.current) return;
      if (sim.dataset_id !== activeEvent?.dataset_id) throw new Error("Unexpected maneuver dataset. Rerun screening.");
      setLatestManeuverSimulation(sim);
    } catch (err) {
      if (generation !== selection.current) return;
      const detail = err instanceof KesslerApiError ? err.detail : err instanceof Error ? err.message : 'Simulation failed.';
      const retry = err instanceof KesslerApiError && err.isRateLimited
        ? ` (HTTP 429). Retry in ${err.retryAfterSeconds ?? 5}s.` : '';
      setPreviewError(`Trajectory preview unavailable. ${detail}${retry}`);
    }
  };

  const handleApiError = (err: unknown, fallback: string) => {
    if (err instanceof KesslerApiError) {
      if (err.status === 503) {
        setErrorMsg('Orbital data or propagation unavailable. ' + err.detail);
        return;
      }
      if (err.status === 422 || (err.status === 410 && /historical|evaluation reference/i.test(err.detail))) {
        setErrorMsg('Invalid search parameters. ' + err.detail);
        return;
      }
      if (err.isGone || err.status === 410 || err.status === 404) {
        setExpiredResultNotice(
          'The original encounter or orbital snapshot is unavailable or expired. Rerun screening and select the encounter again.',
        );
        return;
      }
      if (err.isRateLimited) {
        setErrorMsg(`${err.detail || 'Maneuver capacity busy'} (HTTP 429). Wait ${err.retryAfterSeconds ?? 5}s before trying again.`);
        return;
      }
      setErrorMsg(err.detail);
      return;
    }
    setErrorMsg(err instanceof Error ? err.message : fallback);
  };

  const previewHours = (end: string | undefined, burn: string) =>
    end ? (Date.parse(end) - Date.parse(burn)) / 3600000 : evalHorizonHours;
  const draft = {
    burn_window_start_utc: burnStartIso, burn_window_end_utc: burnEndIso,
    evaluation_horizon_hours: evalHorizonHours, min_delta_v_m_s: minDv, max_delta_v_m_s: maxDv,
    target_separation_km: targetSepKm, search_profile: searchProfile, max_candidates: maxCandidates,
    dynamics_model: dynamicsModel,
  };
  const edited = requested && (evidence?.dynamics !== dynamicsModel ||
    Object.entries(draft).some(([key, value]) => key !== 'dynamics_model' &&
      (key.endsWith('_utc') ? Date.parse(String(value)) !== Date.parse(String(requested[key as keyof typeof requested]))
        : requested[key as keyof typeof requested] !== value)));

  const runSearch = async (optimize: boolean, change?: Change) => {
    if (busy || running.current || !activeEvent || !targetNoradId || !secondaryObj) return;
    const params = { ...draft, ...(change ? { [change.field]: change.value } : {}) };
    const dates = [params.burn_window_start_utc, params.burn_window_end_utc] as const;
    if (dates.some(d => !/(Z|[+-]\d\d:\d\d)$/i.test(d) || !Number.isFinite(Date.parse(d))) ||
        Date.parse(dates[0]) > Date.parse(dates[1]) || Date.parse(dates[1]) >= Date.parse(activeEvent.tca_utc) ||
        !(minDv > 0 && minDv <= maxDv && maxDv <= 100 && targetSepKm > 0 && Number.isFinite(targetSepKm)) ||
        !(params.evaluation_horizon_hours > 0 && params.evaluation_horizon_hours <= 72) ||
        !Number.isInteger(params.max_candidates) || params.max_candidates < 1 || params.max_candidates > 120) {
      setErrorMsg('Invalid parameters. Check UTC offsets, pre-TCA window order, positive ordered ΔV bounds, target, horizon and candidate count.');
      return;
    }
    const previousTarget = requested?.target_separation_km ?? Math.max(15, Number((activeEvent.minimum_separation_km + 5).toFixed(1)));
    if ((targetSepKm < previousTarget || maxDv > (requested?.max_delta_v_m_s ?? 2) ||
      minDv < (requested?.min_delta_v_m_s ?? 0.05)) && !window.confirm(
      'Use these hypothetical simulation limits? Target ' + targetSepKm + ' km and ΔV ' + minDv + '–' + maxDv + ' m/s. Spacecraft capability is unverified. This does not authorize a burn.')) return;
    running.current = true;
    setPreviewError(null);
    setErrorMsg(null);
    setExpiredResultNotice(null);
    const setPending = optimize ? setIsOptimizing : setIsAssessing;
    setPending(true);
    const generation = selection.current;
    try {
      const payload = {
        ...params, permitted_directions: requested?.permitted_directions,
        lead_time_seconds: requested?.lead_time_seconds,
        conjunction_event_id: activeEvent.event_id, dataset_id: activeEvent.dataset_id, target_norad_id: targetNoradId,
        secondary_norad_id: secondaryObj.norad_cat_id, max_wall_clock_seconds: 25,
        evaluation_reference_time_utc: latestScreening?.summary.evaluation_reference_time_utc ?? null,
      };
      if (optimize) {
        const opt = await optimizeManeuver(payload);
        if (generation !== selection.current) return;
        if (opt.dataset_id !== activeEvent?.dataset_id) throw new Error("Unexpected maneuver dataset. Rerun screening.");
        if (!opt.search_evidence && opt.status === 'failed') {
          setErrorMsg('Optimization failed. ' + opt.warnings.join(' '));
          return;
        }
        setLatestOptimization(opt);
        setLatestManeuverAssessment(null);
        setManeuverLink({ resultId: null, conjunctionEventId: null, datasetId: null });
        setLatestManeuverSimulation(null);
        const chosen = opt.selected_balanced ?? opt.selected_min_dv;
        if (chosen) {
          setSimRadialInput(String(chosen.delta_v.radial_m_s));
          setSimAlongTrackInput(String(chosen.delta_v.along_track_m_s));
          setSimCrossTrackInput(String(chosen.delta_v.cross_track_m_s));
          await previewSimulation(activeEvent.event_id, targetNoradId, chosen.burn_time_utc,
            previewHours(opt.search_evidence?.assessment_end_utc, chosen.burn_time_utc), chosen.delta_v);
        }
        return;
      }
      const res = await assessManeuver(payload);
      if (generation !== selection.current) return;
      if (res.dataset_id !== activeEvent.dataset_id || res.conjunction_event_id !== activeEvent.event_id)
        throw new Error("Unexpected maneuver encounter or dataset. Rerun screening.");
      if (!res.search_evidence && res.optimization_status === 'failed') {
        setErrorMsg('Assessment failed. ' + res.warnings.join(' '));
        return;
      }
      setLatestOptimization(null);
      setLatestManeuverSimulation(null);
      setLatestManeuverAssessment(res);
      setManeuverLink({
        resultId: res.result_id,
        conjunctionEventId: res.conjunction_event_id,
        datasetId: res.dataset_id,
      });
      if (res.selected_delta_v && res.selected_burn_time_utc) {
        setSimRadialInput(String(res.selected_delta_v.radial_m_s));
        setSimAlongTrackInput(String(res.selected_delta_v.along_track_m_s));
        setSimCrossTrackInput(String(res.selected_delta_v.cross_track_m_s));
        await previewSimulation(
          activeEvent.event_id,
          targetNoradId,
          res.selected_burn_time_utc,
          previewHours(res.search_evidence?.assessment_end_utc, res.selected_burn_time_utc),
          res.selected_delta_v,
        );
      }
    } catch (err) {
      if (generation !== selection.current) return;
      handleApiError(err, 'Maneuver assessment failed. Check inputs and backend connection.');
    } finally {
      setPending(false);
      running.current = false;
    }
  };

  const handleRunAssessment = () => runSearch(false);
  const handleRunOptimize = () => runSearch(true);
  const applyChange = (change: Change, rerun: boolean) => {
    if (busy || edited || !requested) return;
    if ((rerun || change.field.startsWith('burn')) &&
      !window.confirm('Confirm ' + change.label + ' → ' + change.value + '. Verify mission limits before proceeding.')) return;
    const setters = { max_candidates: setMaxCandidatesInput, burn_window_start_utc: setBurnStartIso,
      burn_window_end_utc: setBurnEndIso, evaluation_horizon_hours: setEvalHorizonHoursInput };
    setters[change.field](String(change.value));
    if (rerun) void runSearch(Boolean(latestOptimization), change);
  };

  const handleQuickSimulate = async () => {
    if (busy || !activeEvent || !targetNoradId) return;
    setErrorMsg(null);
    setExpiredResultNotice(null);
    setIsSimulating(true);
    setPreviewError(null);
    const generation = selection.current;
    try {
      const res = await simulateManeuver({
        conjunction_event_id: activeEvent.event_id, dataset_id: activeEvent.dataset_id,
        target_norad_id: targetNoradId,
        maneuver_time_utc: burnStartIso,
        horizon_hours: evalHorizonHours,
        delta_v: {
          radial_m_s: simRadial,
          along_track_m_s: simAlongTrack,
          cross_track_m_s: simCrossTrack,
        },
        dynamics_model: dynamicsModel,
        evaluation_reference_time_utc: latestScreening?.summary.evaluation_reference_time_utc ?? null,
        output_step_seconds: 60,
      });
      if (generation !== selection.current) return;
      if (res.dataset_id !== activeEvent?.dataset_id) throw new Error("Unexpected maneuver dataset. Rerun screening.");
      setLatestManeuverSimulation(res);
    } catch (err) {
      if (generation !== selection.current) return;
      handleApiError(err, 'Maneuver trajectory simulation failed.');
    } finally {
      setIsSimulating(false);
    }
  };

  const handleVerifyStoredResult = async () => {
    if (!latestManeuverAssessment) return;
    setIsCheckingExpiry(true);
    setExpiredResultNotice(null);
    try {
      await fetchManeuverResult(latestManeuverAssessment.result_id);
    } catch (err) {
      if (err instanceof KesslerApiError && (err.isGone || err.status === 410 || err.status === 404)) {
        setExpiredResultNotice(
          `Stored result ${latestManeuverAssessment.result_id.slice(0, 10)} expired (${err.status}). Re-run assessment to refresh cache.`,
        );
      } else {
        handleApiError(err, 'Could not verify cached maneuver result.');
      }
    } finally {
      setIsCheckingExpiry(false);
    }
  };

  const bindConjunctionEvent = (ev: ConjunctionEvent) => {
    const prim = ev.object_a.category !== 'debris' ? ev.object_a : ev.object_b;
    const sec = prim === ev.object_a ? ev.object_b : ev.object_a;
    setErrorMsg(null);
    setConjunctionContext({
      eventId: ev.event_id,
      primaryNoradId: prim.norad_cat_id,
      secondaryNoradId: sec.norad_cat_id,
      tcaUtc: ev.tca_utc,
      datasetId: ev.dataset_id,
    });
  };

  const handleFindSpacecraftConjunctions = async () => {
    setErrorMsg(null);
    const generation = selection.current;
    setIsRescreeningSpacecraft(true);
    try {
      const startIso =
        clockMode === 'realtime'
          ? realtimeAnchorMs !== null
            ? new Date().toISOString()
            : undefined
          : backendReferenceTimeMs
            ? new Date(backendReferenceTimeMs).toISOString()
            : undefined;
      const initialHorizon = Math.max(24, evalHorizonHours);
      let res = await fetchCollisionScreen({
        mode: 'satellites_vs_debris',
        startTime: startIso,
        horizonHours: initialHorizon,
        thresholdKm: 50,
        coarseStepSeconds: 60,
        limit: 100,
      });
      let nextEv = res.events.find(
        (e) => e.object_a.category !== 'debris' || e.object_b.category !== 'debris',
      );
      if (!nextEv && initialHorizon < 72) {
        res = await fetchCollisionScreen({
          mode: 'satellites_vs_debris',
          startTime: startIso,
          horizonHours: 72,
          thresholdKm: 50,
          coarseStepSeconds: 60,
          limit: 100,
        });
        nextEv = res.events.find(
          (e) => e.object_a.category !== 'debris' || e.object_b.category !== 'debris',
        );
      }
      if (generation !== selection.current) return;
      setLatestScreening(res);
      setDatasetIdentity(res.summary.dataset_id);
      if (nextEv) {
        bindConjunctionEvent(nextEv);
      } else {
        setErrorMsg('No active spacecraft vs debris close approaches found within 50 km across 72 h. Open Conjunctions to widen threshold.');
      }
    } catch (err) {
      if (generation === selection.current) handleApiError(err, 'Failed screening active spacecraft conjunctions.');
    } finally {
      setIsRescreeningSpacecraft(false);
    }
  };

  const handleRescreenCompleteForTarget = async () => {
    if (!targetNoradId || busy || isRescreeningSpacecraft) return;
    setErrorMsg(null);
    const generation = selection.current;
    setIsRescreeningSpacecraft(true);
    try {
      if (!activeEvent || !secondaryObj || !latestScreening) return;
      const tca = Date.parse(activeEvent.tca_utc);
      const parent = latestScreening.summary;
      const reference = Date.parse(parent.evaluation_reference_time_utc);
      if (!Number.isFinite(tca) || !Number.isFinite(reference) || tca <= reference) {
        setErrorMsg('Select an upcoming encounter relative to the screening reference.');
        return;
      }
      // Keep the encounter inside a bounded interval even for a multi-day parent job.
      const start = Math.max(reference, tca - 3 * 3600_000);
      const res = await fetchCollisionScreen({
        mode: 'single_vs_all',
        targetNoradId,
        startTime: new Date(start).toISOString(),
        horizonHours: 6,
        thresholdKm: parent.threshold_km,
        coarseStepSeconds: Math.min(60, parent.coarse_step_seconds),
        limit: 100,
      });
      if (generation !== selection.current) return;
      const coverage = res.summary;
      if (coverage.completeness !== 'complete') {
        setErrorMsg(`Rescreen remains ${coverage.completeness} (${coverage.fully_screened_pairs}/${coverage.eligible_pairs} pairs). ${coverage.warnings.join(' ')}`);
        return;
      }
      const secId = secondaryObj.norad_cat_id;
      const distance = (e: ConjunctionEvent) => Math.abs(Date.parse(e.tca_utc) - tca);
      const matchingEv = res.events.filter((e) =>
        e.dataset_id === coverage.dataset_id && distance(e) <= 60_000 &&
        ((e.object_a.norad_cat_id === targetNoradId && e.object_b.norad_cat_id === secId) ||
         (e.object_b.norad_cat_id === targetNoradId && e.object_a.norad_cat_id === secId)),
      ).sort((a, b) => distance(a) - distance(b))[0];
      if (!matchingEv) {
        setErrorMsg('No matching pair within one minute of the selected TCA. Original evidence retained. Review the latest Conjunctions before proceeding.');
        return;
      }
      setLatestScreening(res);
      setDatasetIdentity(coverage.dataset_id);
      bindConjunctionEvent(matchingEv);
    } catch (err) {
      if (generation === selection.current) handleApiError(err, 'Failed running complete Single-vs-All rescreening.');
    } finally {
      setIsRescreeningSpacecraft(false);
    }
  };

  const osculatingDiff = useMemo(() => {
    if (!latestManeuverSimulation) return null;
    const pre = computeOsculatingElementsFromGcrs(
      latestManeuverSimulation.initial_pre_maneuver_state.position_gcrs_km,
      latestManeuverSimulation.initial_pre_maneuver_state.velocity_gcrs_km_s,
    );
    const post = computeOsculatingElementsFromGcrs(
      latestManeuverSimulation.initial_post_maneuver_state.position_gcrs_km,
      latestManeuverSimulation.initial_post_maneuver_state.velocity_gcrs_km_s,
    );
    if (!pre || !post) return null;
    return { pre, post };
  }, [latestManeuverSimulation]);

  const tradeSpacePoints = useMemo(() => {
    if (latestOptimization) {
      const selectedId =
        latestOptimization.selected_balanced?.candidate_id;
      return latestOptimization.all_candidates.filter(c => c.post_maneuver_closest_approach.minimum_separation_km != null).map((c) => ({
        candidateId: c.candidate_id,
        deltaVMag: Number(c.delta_v.magnitude_m_s.toFixed(3)),
        achievedMissKm: Number((c.post_maneuver_closest_approach.minimum_separation_km ?? 0).toFixed(3)),
        pareto: c.is_pareto_optimal,
        conflicts: 0,
        isSelected: c.candidate_id === selectedId,
      }));
    }
    if (!latestManeuverAssessment) return [];
    const finalists = latestManeuverAssessment.evaluated_finalist_outcomes.filter(f => f.original_encounter_comparison?.maneuvered_separation_km != null).map((f) => ({
      candidateId: f.candidate_id,
      deltaVMag: Number(f.delta_v.magnitude_m_s.toFixed(3)),
      achievedMissKm:
        f.original_encounter_comparison?.maneuvered_separation_km !== null &&
        f.original_encounter_comparison?.maneuvered_separation_km !== undefined
          ? Number(f.original_encounter_comparison.maneuvered_separation_km.toFixed(3))
          : 0,
      pareto: true,
      conflicts: f.conflict_count,
      isSelected: f.candidate_id === latestManeuverAssessment.selected_candidate?.candidate_id,
    }));
    if (
      finalists.length === 0 &&
      latestManeuverAssessment.selected_candidate?.post_maneuver_closest_approach.minimum_separation_km != null &&
      latestManeuverAssessment.selected_delta_v
    ) {
      const miss =
        latestManeuverAssessment.selected_candidate.post_maneuver_closest_approach.minimum_separation_km ?? 0;
      finalists.push({
        candidateId: latestManeuverAssessment.selected_candidate.candidate_id,
        deltaVMag: Number(latestManeuverAssessment.selected_delta_v.magnitude_m_s.toFixed(3)),
        achievedMissKm: Number(miss.toFixed(3)),
        pareto: true,
        conflicts: latestManeuverAssessment.secondary_screening?.conflict_count ?? 0,
        isSelected: true,
      });
    }
    return finalists;
  }, [latestManeuverAssessment, latestOptimization]);

  const secondaryEncounters = useMemo(() => {
    const list = latestManeuverAssessment?.secondary_screening?.secondary_encounters ?? [];
    if (secondaryFilter === 'conflicts') {
      return list.filter((s) => s.violates_secondary_constraint || s.crosses_reporting_threshold);
    }
    return list;
  }, [latestManeuverAssessment, secondaryFilter]);

  const parentScreeningIncomplete =
    latestScreening != null && latestScreening.summary.completeness !== 'complete';

  const rejectionReasons = useMemo(() => {
    const items: { label: string; detail: string }[] = [];
    const outcomes = evidence?.outcomes ?? {};
    const belowTarget = outcomes.suitable_below_target ?? 0;
    const reqVal = outcomes.requires_additional_validation ?? 0;
    const numFail =
      (outcomes.unsuitable_failed_or_terminated ?? 0) +
      (outcomes.unsuitable_insufficient_validation ?? 0) +
      (outcomes.unsuitable_excessive_disagreement ?? 0) +
      (outcomes.numerical_failure ?? 0);
    if (belowTarget > 0) {
      const targetVal = requested?.target_separation_km ?? targetSepKm;
      const bestText =
        evidence?.best_valid_minimum_km != null && evidence.best_valid_minimum_km < targetVal
          ? ` (largest achieved ${evidence.best_valid_minimum_km.toFixed(3)} km vs ${targetVal} km target)`
          : '';
      items.push({
        label: `Target separation not met (${belowTarget})`,
        detail: `Evaluated burns were dynamically valid but remained below target separation${bestText}.`,
      });
    }
    if (reqVal > 0) {
      const causes: string[] = [];
      if (parentScreeningIncomplete) causes.push('incomplete parent screening');
      if (evidence?.freshness.some((f) => f !== 'fresh')) causes.push(`stale orbital data (${evidence.freshness.join(' / ')})`);
      if (result?.warnings.some((w) => /disagreement|cross-burn/i.test(w))) causes.push('numerical/SGP4 model disagreement');
      items.push({
        label: `Additional validation required (${reqVal})`,
        detail: causes.length
          ? `Blocked by ${causes.join(', ')}.`
          : 'Candidates required additional validation before operational consideration.',
      });
    }
    if (numFail > 0) {
      items.push({
        label: `Numerical or model failure (${numFail})`,
        detail: 'One or more candidate burns failed integration tolerances or exceeded model disagreement limits.',
      });
    }
    if (
      latestManeuverAssessment &&
      !latestOptimization &&
      (latestManeuverAssessment.final_status === 'screened_candidate_secondary_conflict' ||
        latestManeuverAssessment.reason_codes.includes('SECONDARY_CONSTRAINT_VIOLATED'))
    ) {
      items.push({
        label: 'Secondary collision risk',
        detail: 'Primary-feasible finalists violated minimum separation against another catalog object during secondary screening.',
      });
    }
    if (status === 'partial_search') {
      items.push({
        label: 'Candidate or time budget reached',
        detail: 'Search terminated early at the configured candidate or wall-clock budget.',
      });
    }
    return items;
  }, [evidence, requested, targetSepKm, parentScreeningIncomplete, result, latestManeuverAssessment, latestOptimization, status]);

  if (!activeEvent) {
    return (
      <div id="main-workspace" className="relative flex flex-1 items-center justify-center px-6 py-20">
        <PageOrbitalBackdrop variant="maneuvers" />
        <div className="relative z-10 glass-panel rounded-2xl p-8 sm:p-10 max-w-lg text-center space-y-5">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl border border-[#0B1220]/16 bg-[#FFFFFF] text-[#0B1220]">
            <Orbit className="h-6 w-6" aria-hidden="true" />
          </div>
          <h1 className="font-display text-2xl sm:text-3xl font-semibold text-[#0B1220]">
            {conjunctionContext.eventId ? "Selected encounter unavailable" : "Bind a conjunction encounter first"}
          </h1>
          <p className="text-base leading-relaxed text-[#3B4558]">
            Run a close-approach sweep in Conjunctions to select an encounter pair for DOP853 burn optimization and secondary catalog screening.
          </p>
          <div className="flex flex-wrap items-center justify-center gap-3">
            <Button
              variant="primary"
              size="md"
              onClick={() => {
                setActiveTab('conjunctions');
                window.scrollTo({ top: 0, behavior: 'smooth' });
              }}
            >
              {conjunctionContext.eventId ? "Rerun Screening" : "Open conjunction screening"}
            </Button>
            <Button
              variant="default"
              size="md"
              disabled={isRescreeningSpacecraft}
              onClick={handleFindSpacecraftConjunctions}
            >
              {isRescreeningSpacecraft ? 'Screening...' : 'Quick-screen spacecraft pairs (50 km)'}
            </Button>
          </div>
          {errorMsg ? (
            <div role="alert" className="text-base text-[#C81E4B] pt-1">
              {errorMsg}
            </div>
          ) : null}
        </div>
      </div>
    );
  }

  const displayDeltaV =
    latestManeuverSimulation?.delta_v ?? (latestOptimization ? null : latestManeuverAssessment?.selected_delta_v) ?? null;

  const isNoSuitableCandidate =
    latestManeuverAssessment?.optimization_status === 'no_suitable_candidate' ||
    latestManeuverAssessment?.final_status === 'no_suitable_candidate';

  const secondaryPartial =
    latestManeuverAssessment?.secondary_screening &&
    latestManeuverAssessment.secondary_screening.completeness !== 'complete';

  return (
    <div id="main-workspace" className="relative flex-1 flex flex-col">
      <PageOrbitalBackdrop variant="maneuvers" />

      <div className="relative z-10 mx-auto flex w-full max-w-[1680px] flex-1 flex-col gap-6 px-4 py-6 md:px-8">
        {/* Safety & Non-Command Studio Header (1 primary green CTA + 2 quiet controls) */}
        <section className="glass-panel rounded-2xl px-6 py-5 space-y-4">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div className="space-y-1.5 max-w-2xl">
              <h1 className="font-display text-3xl sm:text-4xl font-semibold tracking-tight text-[#0B1220]">
                Avoidance trajectory laboratory
              </h1>
            </div>
            <div className="flex flex-wrap items-center gap-3">
              {latestManeuverAssessment && !latestOptimization ? (
                <Button size="sm" variant="default" disabled={isCheckingExpiry} onClick={handleVerifyStoredResult}>
                  <Clock className="h-4 w-4" aria-hidden="true" />
                  <span>{isCheckingExpiry ? 'Checking lease...' : 'Verify lease'}</span>
                </Button>
              ) : null}
              <Button
                size="sm"
                variant={showEnvelopeNotice ? 'activeGlass' : 'default'}
                aria-pressed={showEnvelopeNotice}
                onClick={() => setShowEnvelopeNotice((v) => !v)}
              >
                <Info className="h-4 w-4" aria-hidden="true" />
                <span>Physics envelope</span>
              </Button>
              <Button
                variant="primary"
                size="md"
                disabled={busy || nonDebrisCandidates.length === 0}
                title={
                  nonDebrisCandidates.length === 0
                    ? 'Bind a pair with at least one non-debris spacecraft to run burn assessment'
                    : 'Run end-to-end maneuver optimization and secondary screening'
                }
                onClick={handleRunAssessment}
              >
                <Play className="h-4 w-4" aria-hidden="true" />
                <span>{isAssessing ? 'Assessing...' : 'Run assessment'}</span>
              </Button>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 text-sm">
            <Badge tone="amber">unverified_hypothetical</Badge>
            <Badge tone="neutral">operationally_approved: false</Badge>
          </div>

          {showEnvelopeNotice ? (
            <div className="border-l-2 border-l-[#946200] bg-[#FEF7E6] px-4 py-3.5 text-base text-[#3B4558] leading-relaxed rounded-r-xl">
              <strong className="text-[#0B1220]">Maneuver Verification Envelope:</strong> Impulsive DOP853 burns use central gravity plus J2 perturbations initialized from public GP/OMM states. Finite burn durations, solar radiation pressure, drag uncertainty, and operational command uplinks are excluded.
            </div>
          ) : null}

          {parentScreeningIncomplete ? (
            <div
              role="status"
              className="flex flex-wrap items-center justify-between gap-3 border-l-2 border-l-[#946200] bg-[#FEF7E6] px-4 py-3 text-sm text-[#3B4558] rounded-r-xl"
            >
              <div>
                <strong className="text-[#946200]">Incomplete parent screening ({latestScreening?.summary.completeness.toUpperCase()}):</strong>{' '}
                Parent conjunction screening had incomplete coverage, which forces maneuver candidates to require additional validation. Run a complete Single-vs-All rescreen to refresh trusted evidence.
              </div>
              <Button
                size="sm"
                variant="default"
                disabled={busy || isRescreeningSpacecraft || !targetNoradId}
                onClick={handleRescreenCompleteForTarget}
              >
                {isRescreeningSpacecraft ? 'Rescreening...' : 'Rescreen around TCA (6 h)'}
              </Button>
            </div>
          ) : null}
        </section>

        {/* Left Controls Drawer (360px) & Dominant Right 3D + Analytical Workspace (>75% width on 1920px) */}
        <div className="flex-1 grid grid-cols-1 lg:grid-cols-[360px_1fr] gap-6 items-start">
          <aside className="glass-panel-dense rounded-2xl divide-y divide-[#0B1220]/12 text-base overflow-hidden">
            <section className="p-5 space-y-3.5">
              <div className="flex items-center justify-between gap-2">
                <h2 className="font-display text-lg font-semibold text-[#0B1220]">Encounter binding</h2>
                <span className="text-sm font-semibold text-[#946200] tabular-nums">
                  Miss {activeEvent.minimum_separation_km.toFixed(3)} km
                </span>
              </div>

              <div>
                <label htmlFor="maneuver-event" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                  Conjunction event
                </label>
                <Select
                  id="maneuver-event"
                  value={activeEvent.event_id}
                  onChange={(e) => {
                    const chosen = events.find((ev) => ev.event_id === e.target.value);
                    if (chosen) bindConjunctionEvent(chosen);
                  }}
                  className="w-full"
                >
                  {events.map((ev) => (
                    <option key={ev.event_id} value={ev.event_id}>
                      {ev.object_a.object_name} vs {ev.object_b.object_name} ({ev.minimum_separation_km.toFixed(2)} km)
                    </option>
                  ))}
                </Select>
              </div>

              <div>
                <label htmlFor="maneuver-target" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                  Maneuvering spacecraft (debris excluded)
                </label>
                <Select
                  id="maneuver-target"
                  value={targetNoradId ?? ''}
                  disabled={busy || nonDebrisCandidates.length === 0}
                  onChange={(e) => setTargetNoradId(Number(e.target.value))}
                  className="w-full"
                >
                  {nonDebrisCandidates.length === 0 ? (
                    <option value="">No maneuverable spacecraft in pair</option>
                  ) : (
                    nonDebrisCandidates.map((obj) => (
                      <option key={obj.norad_cat_id} value={obj.norad_cat_id}>
                        {obj.object_name} (#{obj.norad_cat_id}, {formatCategoryLabel(obj.category)})
                      </option>
                    ))
                  )}
                </Select>
              </div>

              <div className="border-l-2 border-l-[#0B1220] pl-3.5 py-1 text-sm tabular-nums space-y-1">
                <div className="font-semibold text-[#0B1220]">TCA {formatUtcTimestamp(activeEvent.tca_utc)}</div>
                <div className="text-[#3B4558]">
                  Partner {secondaryObj?.object_name ?? '—'} ({activeEvent.relative_speed_km_s.toFixed(2)} km/s)
                </div>
              </div>
            </section>

            <section className="p-5 space-y-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="font-display text-lg font-semibold text-[#0B1220]">Maneuver Parameters</h2>
                <div className="flex flex-wrap gap-1.5">
                  {presets.map(([s, e]) => (
                    <button
                      key={s}
                      type="button"
                      onClick={() => applyBurnPreset(s, e)}
                      className="min-h-10 rounded-lg border border-[#0B1220]/20 bg-[#FFFFFF] px-3 py-1 text-sm font-medium text-[#3B4558] hover:border-[#0B1220] hover:text-[#0B1220] cursor-pointer transition-colors"
                    >
                      -{s}m
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div className="col-span-2">
                  <label htmlFor="burn-start" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                    Burn window start (UTC)
                  </label>
                  <Input id="burn-start" value={burnStartIso} onChange={(e) => setBurnStartIso(e.target.value)} />
                </div>
                <div className="col-span-2">
                  <label htmlFor="burn-end" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                    Burn window end (UTC)
                  </label>
                  <Input id="burn-end" value={burnEndIso} onChange={(e) => setBurnEndIso(e.target.value)} />
                  {latestScreening?.summary.reference_time_mode !== 'fixed_demo' &&
                    Date.parse(burnStartIso) <= Date.now() && (
                    <p role="status" className="mt-1 text-sm text-amber-800">
                      The window has already started. Choose future burn times or a later encounter for a live assessment.
                    </p>
                  )}
                </div>
                <div>
                  <label htmlFor="min-dv" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                    Min ΔV (m/s)
                  </label>
                  <Input
                    id="min-dv"
                    type="number"
                    step={0.05}
                    min={0.01}
                    max={100}
                    value={minDvInput}
                    onChange={(e) => setMinDvInput(e.target.value)}
                  />
                </div>
                <div>
                  <label htmlFor="max-dv" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                    Max ΔV (m/s)
                  </label>
                  <Input
                    id="max-dv"
                    type="number"
                    step={0.1}
                    min={0.05}
                    max={100}
                    value={maxDvInput}
                    onChange={(e) => setMaxDvInput(e.target.value)}
                  />
                </div>
                <div>
                  <label htmlFor="target-sep" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                    Target sep (km)
                  </label>
                  <Input
                    id="target-sep"
                    type="number"
                    step={1}
                    min={1}
                    value={targetSepKmInput}
                    onChange={(e) => setTargetSepKmInput(e.target.value)}
                  />
                </div>
                <div>
                  <label htmlFor="eval-horizon" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                    Horizon (h)
                  </label>
                  <Input
                    id="eval-horizon"
                    type="number"
                    step={1}
                    min={1}
                    max={72}
                    value={evalHorizonHoursInput}
                    onChange={(e) => setEvalHorizonHoursInput(e.target.value)}
                  />
                </div>
                <div>
                  <label htmlFor="search-profile" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                    Profile
                  </label>
                  <Select
                    id="search-profile"
                    value={searchProfile}
                    onChange={(e) => setSearchProfile(e.target.value as 'default' | 'extended')}
                    className="w-full"
                  >
                    <option value="default">Default</option>
                    <option value="extended">Extended</option>
                  </Select>
                </div>
                <div>
                  <label htmlFor="dynamics-model" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                    Dynamics
                  </label>
                  <Select
                    id="dynamics-model"
                    value={dynamicsModel}
                    onChange={(e) => setDynamicsModel(e.target.value as 'central_plus_j2' | 'central_gravity')}
                    className="w-full"
                  >
                    <option value="central_plus_j2">Central + J2</option>
                    <option value="central_gravity">Central only</option>
                  </Select>
                </div>
              </div>

              <div className="space-y-2.5 pt-2">
                <div>
                  <label htmlFor="max-candidates" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                    Max candidates
                  </label>
                  <Input
                    id="max-candidates"
                    type="number"
                    min={1}
                    max={120}
                    value={maxCandidatesInput}
                    onChange={(e) => setMaxCandidatesInput(e.target.value)}
                  />
                </div>

                <Button
                  variant="default"
                  size="sm"
                  className="w-full"
                  disabled={busy || nonDebrisCandidates.length === 0}
                  title={
                    nonDebrisCandidates.length === 0
                      ? 'Bind a pair with at least one non-debris spacecraft to optimize a maneuver'
                      : 'Compute burn ΔV vs miss-distance trade space'
                  }
                  onClick={handleRunOptimize}
                >
                  <SlidersHorizontal className="h-4 w-4 text-[#0B1220]" aria-hidden="true" />
                  <span>{isOptimizing ? 'Optimizing maneuver...' : 'Optimize Maneuver'}</span>
                </Button>
              </div>

              {nonDebrisCandidates.length === 0 ? (
                <div
                  role="status"
                  className="rounded-xl border border-[#946200]/30 bg-[#FEF7E6] p-4 text-sm text-[#3B4558] space-y-3"
                >
                  <div className="font-semibold text-[#946200]">
                    Debris-on-debris pair — burns unavailable
                  </div>
                  <p className="leading-relaxed">
                    Both objects are classified as debris. No supported maneuver target is available.
                  </p>
                  <div className="flex flex-wrap gap-2">
                    {firstManeuverableEvent ? (
                      <Button
                        size="sm"
                        variant="ink"
                        onClick={() => bindConjunctionEvent(firstManeuverableEvent)}
                      >
                        Switch to maneuverable pair
                      </Button>
                    ) : (
                      <Button
                        size="sm"
                        variant="ink"
                        disabled={isRescreeningSpacecraft}
                        onClick={handleFindSpacecraftConjunctions}
                      >
                        {isRescreeningSpacecraft ? 'Screening...' : 'Screen spacecraft pairs (50 km)'}
                      </Button>
                    )}
                    <Button size="sm" variant="default" onClick={() => setActiveTab('conjunctions')}>
                      Open Conjunctions
                    </Button>
                  </div>
                </div>
              ) : null}

              {errorMsg ? (
                <div
                  aria-live="polite"
                  className="rounded-xl border border-[#C81E4B]/30 bg-[#FFF1F4] p-3.5 text-sm text-[#C81E4B] flex items-start gap-2"
                >
                  <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
                  <span>{errorMsg}</span>
                </div>
              ) : null}
            </section>

            <section className="p-5 space-y-3.5">
              <div>
                <h2 className="font-display text-lg font-semibold text-[#0B1220]">Single-burn RTN simulator</h2>
                <p className="text-sm text-[#3B4558]">Compare real GCRS baseline vs perturbed trajectories in 3D.</p>
              </div>
              <div className="grid grid-cols-3 gap-2.5">
                <div>
                  <label htmlFor="sim-r" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                    R (m/s)
                  </label>
                  <Input
                    id="sim-r"
                    type="number"
                    step={0.1}
                    value={simRadialInput}
                    onChange={(e) => setSimRadialInput(e.target.value)}
                    onBlur={() => setSimRadialInput(String(simRadial))}
                  />
                </div>
                <div>
                  <label htmlFor="sim-t" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                    T (m/s)
                  </label>
                  <Input
                    id="sim-t"
                    type="number"
                    step={0.1}
                    value={simAlongTrackInput}
                    onChange={(e) => setSimAlongTrackInput(e.target.value)}
                    onBlur={() => setSimAlongTrackInput(String(simAlongTrack))}
                  />
                </div>
                <div>
                  <label htmlFor="sim-n" className="block text-sm font-medium text-[#3B4558] mb-1.5">
                    N (m/s)
                  </label>
                  <Input
                    id="sim-n"
                    type="number"
                    step={0.1}
                    value={simCrossTrackInput}
                    onChange={(e) => setSimCrossTrackInput(e.target.value)}
                    onBlur={() => setSimCrossTrackInput(String(simCrossTrack))}
                  />
                </div>
              </div>
              <Button
                variant="ink"
                size="md"
                className="w-full"
                disabled={busy || !targetNoradId || nonDebrisCandidates.length === 0}
                title={
                  !targetNoradId || nonDebrisCandidates.length === 0
                    ? 'Select a non-debris spacecraft target to simulate a burn trajectory'
                    : 'Propagate perturbed DOP853 trajectory in 3D'
                }
                onClick={handleQuickSimulate}
              >
                {isSimulating ? 'Integrating DOP853...' : 'Simulate trajectory in 3D'}
              </Button>
            </section>
          </aside>

          {/* Right Dominant Analytical 3D Stage */}
          <div className="flex flex-col gap-6 min-w-0">
            {expiredResultNotice ? (
              <div
                role="alert"
                className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#946200]/30 bg-[#FEF7E6] px-6 py-4 text-base text-[#946200]"
              >
                <span>{expiredResultNotice}</span>
                <Button size="sm" onClick={() => setActiveTab('conjunctions')}>Rerun Screening</Button>
                <Button size="sm" variant="warning" onClick={handleRunAssessment} disabled={busy}>
                  <RefreshCw className="h-4 w-4" aria-hidden="true" />
                  <span>Re-run assessment</span>
                </Button>
              </div>
            ) : null}

            {errorMsg ? (
              <div
                role="alert"
                className="flex items-start gap-2.5 rounded-2xl border border-[#C81E4B]/30 bg-[#FFF1F4] px-6 py-4 text-base text-[#C81E4B]"
              >
                <AlertTriangle className="h-5 w-5 shrink-0 mt-0.5" aria-hidden="true" />
                <span>{errorMsg}</span>
              </div>
            ) : null}

            {/* Dominant 3D Comparison Canvas */}
            <section className="glass-panel rounded-2xl overflow-hidden flex flex-col">
              <div className="flex flex-wrap items-center justify-between gap-2 px-6 py-3.5 border-b border-[#0B1220]/12">
                <div className="font-display text-lg font-semibold text-[#0B1220]">
                  Baseline vs maneuvered 3D orbit comparison
                  {previewError && <p role="alert" className="text-sm text-[#C81E4B]">{previewError}</p>}
                </div>
                {latestManeuverSimulation ? (
                  <div className="text-sm">
                    <Badge tone={latestManeuverSimulation.integration_status === 'completed' ? 'mint' : 'amber'}>
                      {latestManeuverSimulation.integration_status}
                    </Badge>
                    <p>Simulated burn {latestManeuverSimulation.maneuver_time_utc} · {latestManeuverSimulation.freshness} · {latestManeuverSimulation.suitability_status}</p>
                  </div>
                ) : (
                  <Badge tone="neutral">Run simulation or assessment</Badge>
                )}
              </div>

              <div className="p-4">
                <div className="relative flex min-h-[440px] rounded-2xl overflow-hidden bg-[#000000] isolate">
                  <GlobeErrorBoundary>
                    <CesiumGlobe
                      viewVariant="maneuver"
                      maneuverSimulation={latestManeuverSimulation ?? undefined}
                      secondaryTrajectory={secondaryTraj}
                    />
                  </GlobeErrorBoundary>
                </div>
              </div>

              {displayDeltaV ? (
                <div className="border-t border-[#0B1220]/12 bg-[#FFFFFF]/70 px-6 py-4">
                  <RtnVectorCompass
                    radialMS={displayDeltaV.radial_m_s}
                    alongTrackMS={displayDeltaV.along_track_m_s}
                    crossTrackMS={displayDeltaV.cross_track_m_s}
                    magnitudeMS={displayDeltaV.magnitude_m_s}
                  />
                </div>
              ) : null}
            </section>

            {latestManeuverSimulation && osculatingDiff ? (
              <section className="glass-panel rounded-2xl px-6 py-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="font-display text-lg font-semibold text-[#0B1220]">
                    Before-vs-after orbital parameter comparison (2-body GCRS)
                  </h3>
                  <Badge tone={latestManeuverSimulation.numerical_diagnostics.diagnostics_passed ? 'mint' : 'amber'}>
                    {latestManeuverSimulation.numerical_diagnostics.diagnostics_passed ? 'DOP853 invariants valid' : 'Check diagnostics'}
                  </Badge>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 divide-x divide-y sm:divide-y-0 divide-[#0B1220]/12 border-y border-[#0B1220]/12 py-3 text-sm tabular-nums">
                  <div className="px-3 py-1">
                    <span className="block text-[#3B4558]">Semi-major axis Δa</span>
                    <span className="text-base text-[#0B7A5C] font-semibold">
                      {(osculatingDiff.post.semiMajorAxisKm - osculatingDiff.pre.semiMajorAxisKm) >= 0 ? '+' : ''}
                      {(osculatingDiff.post.semiMajorAxisKm - osculatingDiff.pre.semiMajorAxisKm).toFixed(3)} km
                    </span>
                  </div>
                  <div className="px-3 py-1">
                    <span className="block text-[#3B4558]">Eccentricity Δe</span>
                    <span className="text-base text-[#0B1220] font-semibold">
                      {(osculatingDiff.post.eccentricity - osculatingDiff.pre.eccentricity).toExponential(2)}
                    </span>
                  </div>
                  <div className="px-3 py-1">
                    <span className="block text-[#3B4558]">Max orbit shift</span>
                    <span className="text-base text-[#946200] font-semibold">
                      {latestManeuverSimulation.maneuver_induced_deviations
                        ? `${latestManeuverSimulation.maneuver_induced_deviations.max_position_diff_km.toFixed(2)} km`
                        : '—'}
                    </span>
                  </div>
                  <div className="px-3 py-1">
                    <span className="block text-[#3B4558]">Inclination Δi</span>
                    <span className="text-base text-[#0B1220] font-semibold">
                      {(osculatingDiff.post.inclinationDeg - osculatingDiff.pre.inclinationDeg).toFixed(4)}°
                    </span>
                  </div>
                  <div className="px-3 py-1">
                    <span className="block text-[#3B4558]">Apogee altitude</span>
                    <span className="text-[#0B1220]">
                      {osculatingDiff.pre.apogeeKm.toFixed(1)} to {osculatingDiff.post.apogeeKm.toFixed(1)} km
                    </span>
                  </div>
                  <div className="px-3 py-1">
                    <span className="block text-[#3B4558]">Perigee altitude</span>
                    <span className="text-[#0B1220]">
                      {osculatingDiff.pre.perigeeKm.toFixed(1)} to {osculatingDiff.post.perigeeKm.toFixed(1)} km
                    </span>
                  </div>
                </div>
              </section>
            ) : null}

            {result && !evidence && status === 'failed' && (
              <p role="alert">Optimization failed. {result.warnings.join(' ')}</p>
            )}
            {result && evidence && requested ? (
              <section className="glass-panel-dense rounded-2xl p-5 space-y-2 text-sm break-words" aria-live="polite">
                <h2 className="font-display text-lg font-semibold">
                  {evidence.demonstration ? 'Archived demonstration' : 'Live'} · {latestOptimization ? 'Unscreened optimization' : 'Assessment'}
                  {busy || edited || errorMsg ? ' · Previous results' : ''}
                </h2>
                {status === 'no_suitable_candidate' && latestOptimization &&
                  <p>No suitable burn in this sample. Other solutions may exist.</p>}
                <p>{status.replaceAll('_', ' ')} · {result.candidates_evaluated} tested at {evidence.burn_times_tested} times · {result.candidates_suitable} met primary constraints</p>
                <p>Requested {requested.burn_window_start_utc} to {requested.burn_window_end_utc}</p>
                <p>Effective {evidence.effective_start_utc} to {requested.burn_window_end_utc} · Assessed through {evidence.assessment_end_utc}</p>
                <p>{requested.min_delta_v_m_s}–{requested.max_delta_v_m_s} m/s · Target {requested.target_separation_km} km · {requested.evaluation_horizon_hours} h from latest burn · {requested.search_profile} · up to {Math.min(requested.max_candidates, evidence.candidate_limit)} candidates · {evidence.dynamics}</p>
                <p>RTN {requested.permitted_directions?.join(', ') ?? 'all modeled directions'} · Minimum lead {requested.lead_time_seconds ?? 0} s</p>
                <p>Orbital freshness {evidence.freshness.join(' / ')}. No covariance. Risk scores are heuristic, not collision probabilities.</p>
                <p>{Object.entries(evidence.outcomes).map(([k,v]) => k.replaceAll('_',' ') + ' ' + v).join(' · ')}</p>
                {rejectionReasons.length > 0 &&
                  (['no_suitable_candidate', 'partial_search', 'failed'].includes(status) ||
                    latestManeuverAssessment?.final_status === 'screened_candidate_secondary_conflict') ? (
                  <div className="rounded-xl border border-[#946200]/25 bg-[#FEF7E6]/70 p-3 space-y-1.5" data-testid="rejection-breakdown">
                    <div className="font-semibold text-[#946200]">Candidate Rejection Breakdown</div>
                    <ul className="list-disc pl-5 space-y-1 text-[#3B4558]">
                      {rejectionReasons.map((item) => (
                        <li key={item.label}>
                          <strong className="text-[#0B1220]">{item.label}:</strong> {item.detail}
                        </li>
                      ))}
                    </ul>
                  </div>
                ) : null}
                {evidence.best_valid_minimum_km != null && <p>Largest validated pair minimum {evidence.best_valid_minimum_km.toFixed(3)} km</p>}
                {!!evidence.omitted_dimensions.length && <p>Insufficient coverage · {evidence.omitted_dimensions.join(', ')}</p>}
                {status === 'partial_search' && <p>Incomplete search. Resource limit reached.</p>}
                {latestManeuverAssessment && !latestOptimization && !latestManeuverAssessment.secondary_screening &&
                  latestManeuverAssessment.evaluated_finalist_outcomes.map(screen => (
                    <p key={screen.candidate_id}>Finalist {screen.candidate_id.slice(0,8)} · {screen.final_status} · {screen.coverage.fully_assessed_objects} of {screen.coverage.eligible_objects} objects fully assessed ({screen.completeness}) · {screen.conflict_count} detected conflicts</p>
                  ))}
                {result.warnings.map((w,i) => <p key={i} className="text-[#946200]">{w}</p>)}
                {(latestOptimization || !latestManeuverAssessment?.evaluated_finalist_outcomes.length) && <p>Secondary screening unverified. No global safety conclusion.</p>}
                {['no_suitable_candidate','partial_search','failed'].includes(status) && <>
                  <h3 className="font-display text-lg font-semibold">Suggested Parameter Changes</h3>
                  <p>Propulsion and allowed directions are unverified. Keep mission separation limits in force.</p>
                  {edited && <p>Inputs changed. Rerun to update suggestions.</p>}
                  {!changes.length && <p>No supported parameter change. Review data quality, coverage and validation before retrying.</p>}
                  {!edited && changes.map(c => <div key={c.field} className="rounded-xl border p-3 space-y-2">
                    <strong>{c.label} · {requested[c.field]} → {c.value}</strong>
                    <p>{c.reason.replaceAll('_', ' ')} {c.benefit} {c.cost}</p>
                    <div className="flex flex-wrap gap-2">
                      <Button size="sm" disabled={busy} onClick={() => applyChange(c,false)}>Apply</Button>
                      <Button size="sm" disabled={busy} onClick={() => applyChange(c,true)}>Apply and Rerun</Button>
                    </div>
                  </div>)}
                </>}
              </section>
            ) : null}

            {tradeSpacePoints.length > 0 ? (
              <section className="glass-panel-dense rounded-2xl px-6 py-5 space-y-3">
                <div>
                  <h3 className="font-display text-lg font-semibold text-[#0B1220]">
                    ΔV trade space (m/s vs achieved miss km)
                  </h3>
                  <p className="text-sm text-[#3B4558]">
                    Evaluated burn candidates {latestOptimization ? `(${latestOptimization.candidates_pareto_optimal} Pareto-optimal)` : ''}
                  </p>
                </div>
                <div className="h-52 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart margin={{ top: 8, right: 14, left: -8, bottom: 4 }}>
                      <CartesianGrid stroke="rgba(11, 18, 32, 0.1)" strokeDasharray="3 3" />
                      <XAxis
                        type="number"
                        dataKey="deltaVMag"
                        name="ΔV Magnitude"
                        unit=" m/s"
                        tick={{ fontSize: 14, fill: DAYLIGHT.secondary }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <YAxis
                        type="number"
                        dataKey="achievedMissKm"
                        name="Achieved Miss"
                        unit=" km"
                        tick={{ fontSize: 14, fill: DAYLIGHT.secondary }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <ZAxis range={[65, 135]} />
                      <Tooltip
                        content={({ payload }) => {
                          const pt = payload?.[0]?.payload as (typeof tradeSpacePoints)[number] | undefined;
                          if (!pt) return null;
                          return (
                            <div className="glass-popover rounded-xl px-4 py-2.5 text-sm text-[#0B1220]">
                              <div className="font-semibold">Candidate {pt.candidateId.slice(0, 8)}</div>
                              <div className="mt-1 text-sm text-[#3B4558] flex gap-4 tabular-nums">
                                <span>ΔV {pt.deltaVMag} m/s</span>
                                <span>Miss {pt.achievedMissKm} km</span>
                              </div>
                            </div>
                          );
                        }}
                      />
                      <Scatter data={tradeSpacePoints}>
                        {tradeSpacePoints.map((pt) => (
                          <Cell
                            key={pt.candidateId}
                            fill={pt.conflicts > 0 ? DAYLIGHT.debris : pt.pareto ? DAYLIGHT.primaryAction : DAYLIGHT.cobalt}
                            stroke={pt.isSelected ? DAYLIGHT.text : '#FFFFFF'}
                            strokeWidth={pt.isSelected ? 2.5 : 1}
                          />
                        ))}
                      </Scatter>
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </section>
            ) : null}
            {latestManeuverAssessment && !latestOptimization ? (
              <div className="glass-panel-dense rounded-2xl overflow-hidden divide-y divide-[#0B1220]/12">
                {isNoSuitableCandidate ? (
                  <div
                    role="status"
                    className="border-l-4 border-l-[#946200] bg-[#FEF7E6] px-6 py-4 text-base space-y-1.5"
                  >
                    <div className="font-semibold text-[#946200]">
                      No suitable candidate found within the tested parameters
                    </div>
                    <p className="text-[#3B4558] leading-relaxed">
                      This search evaluated {latestManeuverAssessment.candidates_evaluated} burns. Other solutions may exist.
                    </p>
                  </div>
                ) : null}

                <section className="px-6 py-5 space-y-5">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="flex flex-wrap items-center gap-3">
                      <h2 className="font-display text-xl font-semibold text-[#0B1220]">Assessment outcome</h2>
                      {latestManeuverAssessment.selected_candidate?.post_maneuver_closest_approach.minimum_separation_km != null &&
                        <span>{latestManeuverAssessment.selected_candidate.candidate_status} · Achieved {latestManeuverAssessment.selected_candidate.post_maneuver_closest_approach.minimum_separation_km.toFixed(3)} km</span>}
                      <Badge tone={latestManeuverAssessment.final_status === 'screened_candidate_meets_modeled_constraints' ? 'mint' : 'amber'}>
                        {latestManeuverAssessment.final_status}
                      </Badge>
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      <Button
                        size="sm"
                        variant="default"
                        onClick={() => {
                          setActiveTab('reports');
                          window.scrollTo({ top: 0, behavior: 'smooth' });
                        }}
                      >
                        Reports dossier
                      </Button>
                      <Button
                        size="sm"
                        variant="default"
                        onClick={() => {
                          setActiveTab('flight-director');
                          window.scrollTo({ top: 0, behavior: 'smooth' });
                        }}
                      >
                        <Bot className="h-4 w-4 text-[#0B1220]" aria-hidden="true" />
                        <span>Ask Kessler Intelligence</span>
                      </Button>
                      <Button
                        size="sm"
                        variant="default"
                        onClick={() => {
                          setActiveTab('earth-orbit');
                          window.scrollTo({ top: 0, behavior: 'smooth' });
                        }}
                      >
                        <Globe2 className="h-4 w-4" aria-hidden="true" />
                        <span>Orbital Picture</span>
                      </Button>
                    </div>
                  </div>

                  <div className="grid grid-cols-2 md:grid-cols-4 gap-6 border-y border-[#0B1220]/12 py-4">
                    <MetricReadout
                      label="Candidates"
                      value={`${latestManeuverAssessment.candidates_suitable} / ${latestManeuverAssessment.candidates_evaluated}`}
                      sublabel="Suitable / evaluated"
                    />
                    <MetricReadout
                      label="Selected ΔV"
                      value={
                        latestManeuverAssessment.selected_delta_v
                          ? `${latestManeuverAssessment.selected_delta_v.magnitude_m_s.toFixed(3)} m/s`
                          : 'None'
                      }
                      sublabel={latestManeuverAssessment.selected_burn_time_utc ? formatUtcTimestamp(latestManeuverAssessment.selected_burn_time_utc) : undefined}
                      accent="mint"
                    />
                    <MetricReadout
                      label="Improvement"
                      value={
                        latestManeuverAssessment.representation_consistent_improvement_km !== null
                          ? `+${latestManeuverAssessment.representation_consistent_improvement_km.toFixed(3)} km`
                          : '—'
                      }
                      accent="mint"
                    />
                    <MetricReadout
                      label="Secondary conflicts"
                      value={
                        latestManeuverAssessment.secondary_screening
                          ? `${latestManeuverAssessment.secondary_screening.conflict_count}`
                          : 'Not screened'
                      }
                      sublabel={
                        latestManeuverAssessment.secondary_screening
                          ? `${latestManeuverAssessment.secondary_screening.newly_introduced_count} new, ${latestManeuverAssessment.secondary_screening.worsened_existing_count} worsened`
                          : 'Partial or unscreened'
                      }
                      accent="amber"
                    />
                  </div>

                  {latestManeuverAssessment.model_disagreement ? (
                    <div className="border-l-2 border-l-[#0B1220] pl-4 text-sm space-y-1">
                      <div className="flex items-center gap-3">
                        <span className="font-semibold text-[#0B1220]">DOP853 vs Analytic SGP4</span>
                        <Badge tone={latestManeuverAssessment.model_disagreement.status === 'acceptable' ? 'mint' : 'amber'}>{latestManeuverAssessment.model_disagreement.status}</Badge>
                      </div>
                      <p className="text-[#3B4558]">{latestManeuverAssessment.model_disagreement.note}</p>
                    </div>
                  ) : null}

                  {latestManeuverAssessment.reason_codes.length > 0 ? (
                    <div className="flex flex-wrap gap-2">
                      {latestManeuverAssessment.reason_codes.map((rc) => (
                        <Badge key={rc} tone="neutral">
                          {rc}
                        </Badge>
                      ))}
                    </div>
                  ) : null}
                </section>

                <div className="grid grid-cols-1 xl:grid-cols-12 divide-y xl:divide-y-0 xl:divide-x divide-[#0B1220]/12">
                  {latestManeuverAssessment.secondary_screening ? (
                    <section className="px-6 py-5 space-y-4 xl:col-span-12">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <h3 className="font-display text-lg font-semibold text-[#0B1220]">
                            Secondary catalog encounters
                          </h3>
                          <p className="text-sm text-[#3B4558]">
                            Assessed {latestManeuverAssessment.secondary_screening.coverage.fully_assessed_objects} of{' '}
                            {latestManeuverAssessment.secondary_screening.coverage.eligible_objects} eligible ({latestManeuverAssessment.secondary_screening.completeness})
                          </p>
                        </div>
                        <div className="inline-flex rounded-2xl bg-[#FFFFFF]/80 border border-[#0B1220]/14 p-1 gap-1">
                          <button
                            type="button"
                            aria-pressed={secondaryFilter === 'all'}
                            onClick={() => setSecondaryFilter('all')}
                            className={cn(
                              'glass-control-item min-h-12 h-12 px-4 text-base rounded-[14px] cursor-pointer',
                              secondaryFilter === 'all' ? 'glass-active-pill text-[#0B1220] font-semibold' : 'text-[#3B4558] hover:text-[#0B1220]',
                            )}
                          >
                            All ({latestManeuverAssessment.secondary_screening.secondary_encounters.length})
                          </button>
                          <button
                            type="button"
                            aria-pressed={secondaryFilter === 'conflicts'}
                            onClick={() => setSecondaryFilter('conflicts')}
                            className={cn(
                              'glass-control-item min-h-12 h-12 px-4 text-base rounded-[14px] cursor-pointer',
                              secondaryFilter === 'conflicts' ? 'glass-active-pill text-[#0B1220] font-semibold' : 'text-[#3B4558] hover:text-[#0B1220]',
                            )}
                          >
                            Conflicts
                          </button>
                        </div>
                      </div>

                      {secondaryPartial ? (
                        <div className="border-l-2 border-l-[#946200] bg-[#FEF7E6] p-3.5 text-sm text-[#946200] rounded-r-xl">
                          Partial screening coverage: {latestManeuverAssessment.secondary_screening.coverage.unexamined_objects} objects remained unexamined. Treat missing checks as incomplete verification, not zero conflicts.
                        </div>
                      ) : null}

                      {secondaryEncounters.length === 0 ? (
                        <p className="py-5 text-center text-base text-[#3B4558]">
                          No secondary encounters match this filter.
                        </p>
                      ) : (
                        <div className="scrollable-region overflow-x-auto max-h-64 border-t border-[#0B1220]/12">
                          <table className="w-full border-collapse text-left text-sm">
                            <thead className="sticky top-0 bg-[#F3F5F9] border-b border-[#0B1220]/14 text-sm text-[#3B4558]">
                              <tr>
                                <th scope="col" className="py-3 pr-3">Secondary</th>
                                <th scope="col" className="px-3 py-3">Nominal (km)</th>
                                <th scope="col" className="px-3 py-3">Maneuvered (km)</th>
                                <th scope="col" className="px-3 py-3">Delta (km)</th>
                                <th scope="col" className="py-3 pl-3">Status</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-[#0B1220]/10 text-sm tabular-nums">
                              {secondaryEncounters.map((enc) => (
                                <tr key={enc.association_id} className="telemetry-row">
                                  <td className="py-3 pr-3">
                                    <div className="font-semibold text-[#0B1220] truncate max-w-[180px]">{enc.secondary_name}</div>
                                    <div className="text-sm text-[#3B4558]">NORAD {enc.secondary_norad_id}</div>
                                  </td>
                                  <td className="px-3 py-3 text-[#3B4558]">
                                    {enc.nominal_separation_km !== null ? `${enc.nominal_separation_km.toFixed(2)}` : '—'}
                                  </td>
                                  <td className="px-3 py-3 font-semibold text-[#0B7A5C]">
                                    {enc.maneuvered_separation_km !== null ? `${enc.maneuvered_separation_km.toFixed(2)}` : '—'}
                                  </td>
                                  <td
                                    className={cn(
                                      'px-3 py-3 font-semibold',
                                      enc.separation_change_km !== null && enc.separation_change_km >= 0
                                        ? 'text-[#0B7A5C]'
                                        : 'text-[#946200]',
                                    )}
                                  >
                                    {enc.separation_change_km !== null
                                      ? `${enc.separation_change_km >= 0 ? '+' : ''}${enc.separation_change_km.toFixed(2)}`
                                      : '—'}
                                  </td>
                                  <td className="py-3 pl-3">
                                    <Badge
                                      tone={
                                        enc.violates_secondary_constraint
                                          ? 'rose'
                                          : enc.crosses_reporting_threshold
                                            ? 'amber'
                                            : 'neutral'
                                      }
                                    >
                                      {enc.association_status}
                                    </Badge>
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </section>
                  ) : null}
                </div>
              </div>
            ) : (
              <section className="glass-panel rounded-2xl p-6 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#0B1220]/12 pb-4">
                  <div>
                    <div className="text-sm font-medium text-[#3B4558]">Bound encounter target</div>
                    <h2 className="font-display text-xl font-semibold text-[#0B1220]">
                      {activeEvent.object_a.object_name} vs {activeEvent.object_b.object_name}
                    </h2>
                  </div>
                  <div className="text-right tabular-nums">
                    <div className="text-sm text-[#3B4558]">Nominal miss distance</div>
                    <div className="font-display text-2xl font-semibold text-[#946200]">
                      {activeEvent.minimum_separation_km.toFixed(3)} km
                    </div>
                  </div>
                </div>
                <p className="text-base text-[#3B4558] leading-relaxed">
                  Maneuver parameters span <strong className="text-[#0B1220]">{minDv}–{maxDv} m/s</strong> ({dynamicsModel === 'central_plus_j2' ? 'Central + J2' : 'Central only'}) targeting <strong className="text-[#0B1220]">{targetSepKm} km</strong> over a {evalHorizonHours} hour evaluation horizon. Click Run assessment above or test a single burn impulse in 3D.
                </p>
              </section>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
