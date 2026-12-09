import type { SimulationTrajectorySample } from '@/types/api';

export const PLAYBACK_SPEEDS = [0.1, 0.25, 0.5, 1, 2, 5, 10] as const;
export type SimulationPlaybackSpeed = (typeof PLAYBACK_SPEEDS)[number];

export type EncounterCameraMode =
  | 'overview'
  | 'close_approach'
  | 'track_primary'
  | 'track_secondary'
  | 'follow_center'
  | 'free_orbit';

export type EncounterRenderPhase =
  | 'genuine_close_approach'
  | 'hypothetical_pre_impact'
  | 'hypothetical_impact_transition'
  | 'hypothetical_post_impact'
  | 'avoidance_comparison';

export interface EncounterRenderingState {
  phase: EncounterRenderPhase;
  intactSpacecraftVisible: boolean;
  impactFlashVisible: boolean;
  debrisCloudVisible: boolean;
  elapsedPostImpactSeconds: number;
  cameraTargetKind: 'pair_midpoint' | 'primary' | 'secondary' | 'debris_centroid';
}

export function computeEncounterRenderingState(params: {
  mode: 'predicted_close_approach' | 'hypothetical_collision';
  tRelSeconds: number;
  showFragments: boolean;
  hasAvoidance: boolean;
  cameraMode: EncounterCameraMode;
}): EncounterRenderingState {
  const { mode, tRelSeconds, showFragments, hasAvoidance, cameraMode } = params;

  const baseTarget: EncounterRenderingState['cameraTargetKind'] =
    cameraMode === 'track_primary'
      ? 'primary'
      : cameraMode === 'track_secondary'
        ? 'secondary'
        : 'pair_midpoint';

  if (mode === 'hypothetical_collision') {
    if (tRelSeconds < 0) {
      return {
        phase: 'hypothetical_pre_impact',
        intactSpacecraftVisible: true,
        impactFlashVisible: false,
        debrisCloudVisible: false,
        elapsedPostImpactSeconds: 0,
        cameraTargetKind: baseTarget,
      };
    }
    if (tRelSeconds <= 1.5) {
      return {
        phase: 'hypothetical_impact_transition',
        intactSpacecraftVisible: false,
        impactFlashVisible: true,
        debrisCloudVisible: showFragments,
        elapsedPostImpactSeconds: Math.max(0, tRelSeconds),
        cameraTargetKind: 'debris_centroid',
      };
    }
    return {
      phase: 'hypothetical_post_impact',
      intactSpacecraftVisible: false,
      impactFlashVisible: false,
      debrisCloudVisible: showFragments,
      elapsedPostImpactSeconds: tRelSeconds,
      cameraTargetKind: 'debris_centroid',
    };
  }

  return {
    phase: hasAvoidance ? 'avoidance_comparison' : 'genuine_close_approach',
    intactSpacecraftVisible: true,
    impactFlashVisible: false,
    debrisCloudVisible: false,
    elapsedPostImpactSeconds: 0,
    cameraTargetKind: baseTarget,
  };
}

export interface InterpolatedEncounterState {
  tRelSeconds: number;
  tUtcIso: string;
  valid: boolean;
  invalidReason: string | null;
  isExactSample: boolean;
  isInterpolated: boolean;
  primaryGcrsKm: [number, number, number] | null;
  secondaryGcrsKm: [number, number, number] | null;
  primaryLocalKm: [number, number, number] | null;
  secondaryLocalKm: [number, number, number] | null;
  primaryItrfKm: [number, number, number] | null;
  secondaryItrfKm: [number, number, number] | null;
  separationKm: number | null;
  relativeSpeedKmS: number | null;
  primaryQuat: [number, number, number, number] | null;
  secondaryQuat: [number, number, number, number] | null;
}

function lerpVec3(
  a: [number, number, number] | null,
  b: [number, number, number] | null,
  alpha: number,
): [number, number, number] | null {
  if (!a || !b) return null;
  return [
    a[0] + (b[0] - a[0]) * alpha,
    a[1] + (b[1] - a[1]) * alpha,
    a[2] + (b[2] - a[2]) * alpha,
  ];
}

function nlerpQuat(
  a: [number, number, number, number] | null,
  b: [number, number, number, number] | null,
  alpha: number,
): [number, number, number, number] | null {
  if (!a || !b) return a ?? b ?? null;
  const dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const sign = dot < 0 ? -1 : 1;
  const x = a[0] + (sign * b[0] - a[0]) * alpha;
  const y = a[1] + (sign * b[1] - a[1]) * alpha;
  const z = a[2] + (sign * b[2] - a[2]) * alpha;
  const w = a[3] + (sign * b[3] - a[3]) * alpha;
  const norm = Math.hypot(x, y, z, w);
  if (!Number.isFinite(norm) || norm < 1e-12) return [0, 0, 0, 1];
  return [x / norm, y / norm, z / norm, w / norm];
}

function distVec3(a: [number, number, number] | null, b: [number, number, number] | null): number | null {
  if (!a || !b) return null;
  const d = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  return Number.isFinite(d) ? d : null;
}

export function interpolateTrajectoryAtTime(
  samples: readonly SimulationTrajectorySample[],
  tRelSeconds: number,
  tcaUtcIso: string,
): InterpolatedEncounterState {
  const tcaMs = Date.parse(tcaUtcIso);
  const targetMs = Number.isFinite(tcaMs) ? tcaMs + tRelSeconds * 1000 : Date.now();
  const clampedIso = new Date(targetMs).toISOString();

  if (samples.length === 0) {
    return {
      tRelSeconds,
      tUtcIso: clampedIso,
      valid: false,
      invalidReason: 'No trajectory samples available.',
      isExactSample: false,
      isInterpolated: false,
      primaryGcrsKm: null,
      secondaryGcrsKm: null,
      primaryLocalKm: null,
      secondaryLocalKm: null,
      primaryItrfKm: null,
      secondaryItrfKm: null,
      separationKm: null,
      relativeSpeedKmS: null,
      primaryQuat: null,
      secondaryQuat: null,
    };
  }

  const first = samples[0]!;
  const last = samples[samples.length - 1]!;
  const clampedT = Math.max(first.t_rel_tca_seconds, Math.min(last.t_rel_tca_seconds, tRelSeconds));

  // Binary search for bracketing samples
  let lo = 0;
  let hi = samples.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (samples[mid]!.t_rel_tca_seconds <= clampedT) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  const s0 = samples[lo]!;
  const s1 = samples[hi]!;
  const eps = 1e-6;

  if (Math.abs(clampedT - s0.t_rel_tca_seconds) <= eps) {
    return sampleToState(s0, true, false);
  }
  if (Math.abs(clampedT - s1.t_rel_tca_seconds) <= eps) {
    return sampleToState(s1, true, false);
  }

  if (!s0.valid || !s1.valid) {
    return {
      tRelSeconds: clampedT,
      tUtcIso: new Date(tcaMs + clampedT * 1000).toISOString(),
      valid: false,
      invalidReason: s0.invalid_reason ?? s1.invalid_reason ?? 'Invalid trajectory interval.',
      isExactSample: false,
      isInterpolated: true,
      primaryGcrsKm: null,
      secondaryGcrsKm: null,
      primaryLocalKm: null,
      secondaryLocalKm: null,
      primaryItrfKm: null,
      secondaryItrfKm: null,
      separationKm: null,
      relativeSpeedKmS: null,
      primaryQuat: null,
      secondaryQuat: null,
    };
  }

  const dt = s1.t_rel_tca_seconds - s0.t_rel_tca_seconds;
  const alpha = dt > eps ? (clampedT - s0.t_rel_tca_seconds) / dt : 0;

  const primaryGcrsKm = lerpVec3(s0.primary_gcrs_km, s1.primary_gcrs_km, alpha);
  const secondaryGcrsKm = lerpVec3(s0.secondary_gcrs_km, s1.secondary_gcrs_km, alpha);
  const primaryLocalKm = lerpVec3(s0.primary_local_km, s1.primary_local_km, alpha);
  const secondaryLocalKm = lerpVec3(s0.secondary_local_km, s1.secondary_local_km, alpha);
  const primaryItrfKm = lerpVec3(s0.primary_itrf_km, s1.primary_itrf_km, alpha);
  const secondaryItrfKm = lerpVec3(s0.secondary_itrf_km, s1.secondary_itrf_km, alpha);
  const separationKm = distVec3(primaryGcrsKm, secondaryGcrsKm);
  const relativeSpeedKmS =
    s0.relative_speed_gcrs_km_s !== null && s1.relative_speed_gcrs_km_s !== null
      ? s0.relative_speed_gcrs_km_s + (s1.relative_speed_gcrs_km_s - s0.relative_speed_gcrs_km_s) * alpha
      : null;

  return {
    tRelSeconds: clampedT,
    tUtcIso: new Date(tcaMs + clampedT * 1000).toISOString(),
    valid: primaryGcrsKm !== null && secondaryGcrsKm !== null,
    invalidReason: null,
    isExactSample: false,
    isInterpolated: true,
    primaryGcrsKm,
    secondaryGcrsKm,
    primaryLocalKm,
    secondaryLocalKm,
    primaryItrfKm,
    secondaryItrfKm,
    separationKm,
    relativeSpeedKmS,
    primaryQuat: nlerpQuat(s0.primary_orientation_quat, s1.primary_orientation_quat, alpha),
    secondaryQuat: nlerpQuat(s0.secondary_orientation_quat, s1.secondary_orientation_quat, alpha),
  };
}

function sampleToState(
  s: SimulationTrajectorySample,
  isExactSample: boolean,
  isInterpolated: boolean,
): InterpolatedEncounterState {
  return {
    tRelSeconds: s.t_rel_tca_seconds,
    tUtcIso: s.t_utc,
    valid: s.valid,
    invalidReason: s.invalid_reason,
    isExactSample,
    isInterpolated,
    primaryGcrsKm: s.primary_gcrs_km,
    secondaryGcrsKm: s.secondary_gcrs_km,
    primaryLocalKm: s.primary_local_km,
    secondaryLocalKm: s.secondary_local_km,
    primaryItrfKm: s.primary_itrf_km,
    secondaryItrfKm: s.secondary_itrf_km,
    separationKm: s.separation_km,
    relativeSpeedKmS: s.relative_speed_gcrs_km_s,
    primaryQuat: s.primary_orientation_quat,
    secondaryQuat: s.secondary_orientation_quat,
  };
}

export function formatDistanceAuto(km: number | null | undefined): string {
  if (km === null || km === undefined || !Number.isFinite(km)) return 'N/A';
  if (Math.abs(km) < 1.0) {
    return `${(km * 1000).toFixed(1)} m`;
  }
  return `${km.toFixed(3)} km`;
}

export function formatRelativeTcaTime(tRelSeconds: number): string {
  const sign = tRelSeconds < -0.05 ? 'T-' : tRelSeconds > 0.05 ? 'T+' : 'TCA ';
  const abs = Math.abs(tRelSeconds);
  if (abs < 0.05) return 'TCA (0.0s)';
  return `${sign}${abs.toFixed(1)}s`;
}
