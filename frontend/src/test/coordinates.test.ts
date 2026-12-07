import { describe, expect, it } from 'vitest';
import {
  computeEstimatedApsisKm,
  computeOsculatingElementsFromGcrs,
  gcrsKmToEcefMeters,
  interpolateTrajectorySample,
  isValidGeographicPosition,
  segmentTrajectoryForGlobe,
  toCesiumDegreesPoint,
} from '@/lib/coordinates';
import type { TrajectorySample } from '@/types/api';

function makeSample(iso: string, lat: number, lon: number, altKm: number, speed = 7.66): TrajectorySample {
  return {
    timestamp_utc: iso,
    position: { x_km: 6700, y_km: 0, z_km: 0 },
    velocity: { vx_km_s: 0, vy_km_s: speed, vz_km_s: 0, speed_km_s: speed },
    geographic: { latitude_deg: lat, longitude_deg: lon, altitude_km: altKm },
  };
}

describe('coordinates and trajectory math', () => {
  it('converts valid WGS84 coordinates to Cesium lon/lat/meters order and rejects invalid values', () => {
    const pt = toCesiumDegreesPoint({ latitude_deg: 51.64, longitude_deg: -120.5, altitude_km: 420.25 });
    expect(pt).toEqual({ longitudeDeg: -120.5, latitudeDeg: 51.64, altitudeMeters: 420250 });

    expect(isValidGeographicPosition({ latitude_deg: 91, longitude_deg: 0, altitude_km: 400 })).toBe(false);
    expect(isValidGeographicPosition({ latitude_deg: 0, longitude_deg: 181, altitude_km: 400 })).toBe(false);
    expect(isValidGeographicPosition({ latitude_deg: 0, longitude_deg: 0, altitude_km: Number.NaN })).toBe(false);
    expect(toCesiumDegreesPoint({ latitude_deg: 0, longitude_deg: 0, altitude_km: Number.POSITIVE_INFINITY })).toBeNull();
  });

  it('computes estimated two-body perigee and apogee from OMM elements and rejects invalid elements', () => {
    const apsis = computeEstimatedApsisKm(15.5, 0.0006);
    expect(apsis).not.toBeNull();
    if (apsis) {
      expect(apsis.perigeeAltitudeKm).toBeGreaterThan(390);
      expect(apsis.apogeeAltitudeKm).toBeGreaterThan(apsis.perigeeAltitudeKm);
    }
    expect(computeEstimatedApsisKm(0, 0.001)).toBeNull();
    expect(computeEstimatedApsisKm(15.5, 1.0)).toBeNull();
    expect(computeEstimatedApsisKm(null, 0.001)).toBeNull();
  });

  it('segments trajectories across antimeridian crossings, temporal gaps, and invalid samples', () => {
    const samples: TrajectorySample[] = [
      makeSample('2026-11-28T06:00:00Z', 10, 178, 420),
      makeSample('2026-11-28T06:01:00Z', 11, 179.5, 421),
      makeSample('2026-11-28T06:02:00Z', 12, -179.0, 422),
      makeSample('2026-11-28T06:03:00Z', 13, -177.5, 423),
      makeSample('2026-11-28T06:10:00Z', 15, -170.0, 425),
      makeSample('2026-11-28T06:11:00Z', 16, -168.5, 426),
    ];
    const segments = segmentTrajectoryForGlobe(samples, 60);
    expect(segments).toHaveLength(3);
    expect(segments[0]).toHaveLength(2);
    expect(segments[1]).toHaveLength(2);
    expect(segments[2]).toHaveLength(2);
  });

  it('interpolates only between valid adjacent samples and never extrapolates outside bounds', () => {
    const samples: TrajectorySample[] = [
      makeSample('2026-11-28T06:00:00Z', 0, 179, 400, 7.6),
      makeSample('2026-11-28T06:01:00Z', 2, -179, 410, 7.8),
    ];
    const t0 = Date.parse('2026-11-28T06:00:00Z');
    const mid = interpolateTrajectorySample(samples, t0 + 30_000, 60);
    expect(mid).not.toBeNull();
    expect(mid?.isInterpolated).toBe(true);
    expect(mid?.geographic.latitude_deg).toBeCloseTo(1, 5);
    expect(Math.abs(mid?.geographic.longitude_deg ?? 0)).toBeCloseTo(180, 5);
    expect(mid?.geographic.altitude_km).toBeCloseTo(405, 5);

    expect(interpolateTrajectorySample(samples, t0 - 1000, 60)).toBeNull();
    expect(interpolateTrajectorySample(samples, t0 + 61_000, 60)).toBeNull();
  });

  it('transforms GCRS km vectors to ECEF meters and computes osculating orbital elements from GCRS state vectors', () => {
    const ecef = gcrsKmToEcefMeters({ x_km: 6780, y_km: 0, z_km: 400 }, '2026-12-03T12:00:00Z');
    expect(ecef).not.toBeNull();
    if (ecef) {
      expect(Math.hypot(ecef.x, ecef.y, ecef.z)).toBeCloseTo(Math.hypot(6780, 400) * 1000, 1);
    }
    expect(gcrsKmToEcefMeters({ x_km: Number.NaN, y_km: 0, z_km: 0 }, '2026-12-03T12:00:00Z')).toBeNull();

    const osc = computeOsculatingElementsFromGcrs(
      { x_km: 6780, y_km: 0, z_km: 0 },
      { vx_km_s: 0, vy_km_s: 4.8, vz_km_s: 6.0, speed_km_s: 7.6837 },
    );
    expect(osc).not.toBeNull();
    if (osc) {
      expect(osc.semiMajorAxisKm).toBeGreaterThan(6700);
      expect(osc.inclinationDeg).toBeCloseTo(51.34, 1);
      expect(osc.periodMinutes).toBeGreaterThan(85);
    }
  });
});
