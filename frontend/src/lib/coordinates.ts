import type { GeographicPosition, TrajectorySample } from '@/types/api';

const EARTH_MU_KM3_S2 = 398600.4418;
const EARTH_EQUATORIAL_RADIUS_KM = 6378.137;

export interface EstimatedApsisKm {
  semiMajorAxisKm: number;
  perigeeAltitudeKm: number;
  apogeeAltitudeKm: number;
}

export interface CesiumDegreesPoint {
  longitudeDeg: number;
  latitudeDeg: number;
  altitudeMeters: number;
}

export interface InterpolatedGeographicState {
  geographic: GeographicPosition;
  speedKmS: number;
  timestampMs: number;
  isInterpolated: boolean;
}

export function isValidTimestampMs(iso: string | null | undefined): number | null {
  if (!iso) return null;
  const ms = Date.parse(iso);
  return Number.isFinite(ms) ? ms : null;
}

export function isValidGeographicPosition(geo: GeographicPosition | null | undefined): geo is GeographicPosition {
  if (!geo) return false;
  return (
    Number.isFinite(geo.latitude_deg) &&
    geo.latitude_deg >= -90 &&
    geo.latitude_deg <= 90 &&
    Number.isFinite(geo.longitude_deg) &&
    geo.longitude_deg >= -180 &&
    geo.longitude_deg <= 180 &&
    Number.isFinite(geo.altitude_km) &&
    geo.altitude_km >= -100 &&
    geo.altitude_km <= 200000
  );
}

export function toMetersFromKm(km: number): number {
  return km * 1000;
}

export function toCesiumDegreesPoint(geo: GeographicPosition): CesiumDegreesPoint | null {
  if (!isValidGeographicPosition(geo)) return null;
  return {
    longitudeDeg: geo.longitude_deg,
    latitudeDeg: geo.latitude_deg,
    altitudeMeters: toMetersFromKm(geo.altitude_km),
  };
}

export function computeEstimatedApsisKm(
  meanMotionRevPerDay: number | null | undefined,
  eccentricity: number | null | undefined,
): EstimatedApsisKm | null {
  if (
    meanMotionRevPerDay === null ||
    meanMotionRevPerDay === undefined ||
    !Number.isFinite(meanMotionRevPerDay) ||
    meanMotionRevPerDay <= 0 ||
    eccentricity === null ||
    eccentricity === undefined ||
    !Number.isFinite(eccentricity) ||
    eccentricity < 0 ||
    eccentricity >= 1
  ) {
    return null;
  }
  const nRadPerSec = (meanMotionRevPerDay * 2 * Math.PI) / 86400;
  const semiMajorAxisKm = Math.cbrt(EARTH_MU_KM3_S2 / (nRadPerSec * nRadPerSec));
  const perigeeAltitudeKm = semiMajorAxisKm * (1 - eccentricity) - EARTH_EQUATORIAL_RADIUS_KM;
  const apogeeAltitudeKm = semiMajorAxisKm * (1 + eccentricity) - EARTH_EQUATORIAL_RADIUS_KM;
  if (!Number.isFinite(perigeeAltitudeKm) || !Number.isFinite(apogeeAltitudeKm)) {
    return null;
  }
  return {
    semiMajorAxisKm,
    perigeeAltitudeKm,
    apogeeAltitudeKm,
  };
}

export function segmentTrajectoryForGlobe(
  samples: readonly TrajectorySample[],
  stepSeconds: number,
): CesiumDegreesPoint[][] {
  const segments: CesiumDegreesPoint[][] = [];
  let current: CesiumDegreesPoint[] = [];
  let prevTimeMs: number | null = null;
  let prevLon: number | null = null;
  const maxGapMs = Math.max(stepSeconds, 1) * 1.5 * 1000;

  for (const sample of samples) {
    const tMs = isValidTimestampMs(sample.timestamp_utc);
    const pt = toCesiumDegreesPoint(sample.geographic);
    if (tMs === null || pt === null) {
      if (current.length >= 2) segments.push(current);
      current = [];
      prevTimeMs = null;
      prevLon = null;
      continue;
    }
    const hasTemporalGap = prevTimeMs !== null && (tMs - prevTimeMs > maxGapMs || tMs <= prevTimeMs);
    const crossesAntimeridian = prevLon !== null && Math.abs(pt.longitudeDeg - prevLon) > 180;
    if (hasTemporalGap || crossesAntimeridian) {
      if (current.length >= 2) segments.push(current);
      current = [];
    }
    current.push(pt);
    prevTimeMs = tMs;
    prevLon = pt.longitudeDeg;
  }

  if (current.length >= 2) {
    segments.push(current);
  }
  return segments;
}

export function interpolateTrajectorySample(
  samples: readonly TrajectorySample[],
  targetTimeMs: number,
  maxStepSeconds: number,
): InterpolatedGeographicState | null {
  if (!Number.isFinite(targetTimeMs) || samples.length === 0) return null;

  const valid: Array<{ sample: TrajectorySample; tMs: number }> = [];
  for (const s of samples) {
    const tMs = isValidTimestampMs(s.timestamp_utc);
    if (tMs !== null && isValidGeographicPosition(s.geographic)) {
      valid.push({ sample: s, tMs });
    }
  }
  if (valid.length === 0) return null;

  const first = valid[0];
  const last = valid[valid.length - 1];
  if (!first || !last) return null;
  if (targetTimeMs < first.tMs || targetTimeMs > last.tMs) {
    return null;
  }

  if (targetTimeMs === first.tMs) {
    return {
      geographic: first.sample.geographic,
      speedKmS: first.sample.velocity.speed_km_s,
      timestampMs: first.tMs,
      isInterpolated: false,
    };
  }

  const maxGapMs = Math.max(maxStepSeconds, 1) * 1.5 * 1000;
  for (let i = 0; i < valid.length - 1; i += 1) {
    const a = valid[i];
    const b = valid[i + 1];
    if (!a || !b) continue;
    if (targetTimeMs >= a.tMs && targetTimeMs <= b.tMs) {
      if (b.tMs - a.tMs > maxGapMs || b.tMs <= a.tMs) {
        return null;
      }
      if (targetTimeMs === a.tMs) {
        return {
          geographic: a.sample.geographic,
          speedKmS: a.sample.velocity.speed_km_s,
          timestampMs: a.tMs,
          isInterpolated: false,
        };
      }
      if (targetTimeMs === b.tMs) {
        return {
          geographic: b.sample.geographic,
          speedKmS: b.sample.velocity.speed_km_s,
          timestampMs: b.tMs,
          isInterpolated: false,
        };
      }
      const alpha = (targetTimeMs - a.tMs) / (b.tMs - a.tMs);
      let lonA = a.sample.geographic.longitude_deg;
      let lonB = b.sample.geographic.longitude_deg;
      if (Math.abs(lonB - lonA) > 180) {
        if (lonB > lonA) lonA += 360;
        else lonB += 360;
      }
      let lon = lonA + (lonB - lonA) * alpha;
      if (lon > 180) lon -= 360;
      if (lon < -180) lon += 360;
      const lat = a.sample.geographic.latitude_deg + (b.sample.geographic.latitude_deg - a.sample.geographic.latitude_deg) * alpha;
      const alt = a.sample.geographic.altitude_km + (b.sample.geographic.altitude_km - a.sample.geographic.altitude_km) * alpha;
      const spd = a.sample.velocity.speed_km_s + (b.sample.velocity.speed_km_s - a.sample.velocity.speed_km_s) * alpha;
      return {
        geographic: {
          latitude_deg: lat,
          longitude_deg: lon,
          altitude_km: alt,
        },
        speedKmS: spd,
        timestampMs: targetTimeMs,
        isInterpolated: true,
      };
    }
  }
  return null;
}

export function formatUtcTimestamp(isoOrMs: string | number | null | undefined): string {
  if (isoOrMs === null || isoOrMs === undefined) return 'Unavailable';
  const d = typeof isoOrMs === 'number' ? new Date(isoOrMs) : new Date(isoOrMs);
  if (!Number.isFinite(d.getTime())) return 'Invalid timestamp';
  return d.toISOString().replace('T', ' ').replace(/\.\d{3}Z$/, ' UTC');
}
