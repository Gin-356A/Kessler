/**
 * Step 9: Deterministic, bounded illustrative fragmentation & dispersion model.
 *
 * Scientific honesty & scope:
 * - Only active inside explicitly counterfactual `hypothetical_collision` scenarios.
 * - Uses a deterministic seeded PRNG (Mulberry32) and normalized spherical/planar
 *   velocity dispersion around the hypothetical impact point.
 * - Uses local linear motion valid strictly over short simulation windows (<= 600 s);
 *   does NOT perform long-term orbital propagation, assign orbital elements, or
 *   claim NASA Standard Breakup Model fidelity.
 */

export const MAX_REPRESENTATIVE_FRAGMENTS = 250;
export const DEFAULT_REPRESENTATIVE_FRAGMENTS = 64;

export interface FragmentPointSample {
  id: string;
  dx_km: number;
  dy_km: number;
  dz_km: number;
  vx_km_s: number;
  vy_km_s: number;
  vz_km_s: number;
  dispersion_speed_km_s: number;
}

export interface FragmentDispersionSummary {
  fragmentCount: number;
  elapsedPostImpactSeconds: number;
  maxDispersionRadiusKm: number;
  meanDispersionSpeedKmS: number;
  modelNote: string;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function generateRepresentativeFragments(
  seed: number,
  requestedCount: number = DEFAULT_REPRESENTATIVE_FRAGMENTS,
  relativeSpeedKmS: number = 10.0,
): FragmentPointSample[] {
  const count = Math.max(
    1,
    Math.min(MAX_REPRESENTATIVE_FRAGMENTS, Math.floor(Number.isFinite(requestedCount) ? requestedCount : DEFAULT_REPRESENTATIVE_FRAGMENTS)),
  );
  const safeRelSpeed = Number.isFinite(relativeSpeedKmS) && relativeSpeedKmS > 0 ? relativeSpeedKmS : 10.0;
  const rng = mulberry32(seed);
  const fragments: FragmentPointSample[] = [];

  // Illustrative ejecta speed scale capped at 12% of encounter relative speed
  const maxEjectaKmS = Math.min(1.5, Math.max(0.05, safeRelSpeed * 0.12));

  for (let i = 0; i < count; i++) {
    const u = rng() * 2 - 1;
    const theta = rng() * Math.PI * 2;
    const sinPhi = Math.sqrt(Math.max(0, 1 - u * u));
    const dirX = sinPhi * Math.cos(theta);
    const dirY = sinPhi * Math.sin(theta);
    const dirZ = u;

    const speed = (0.15 + 0.85 * rng()) * maxEjectaKmS;
    const initialOffsetKm = 0.005 * rng();

    fragments.push({
      id: `frag_${seed}_${i}`,
      dx_km: dirX * initialOffsetKm,
      dy_km: dirY * initialOffsetKm,
      dz_km: dirZ * initialOffsetKm,
      vx_km_s: dirX * speed,
      vy_km_s: dirY * speed,
      vz_km_s: dirZ * speed,
      dispersion_speed_km_s: speed,
    });
  }

  return fragments;
}

export function summarizeFragmentDispersion(
  fragments: readonly FragmentPointSample[],
  tRelTcaSeconds: number,
): FragmentDispersionSummary {
  const elapsed = Math.max(0, tRelTcaSeconds);
  let maxRadius = 0;
  let sumSpeed = 0;

  for (const f of fragments) {
    sumSpeed += f.dispersion_speed_km_s;
    const rx = f.dx_km + f.vx_km_s * elapsed;
    const ry = f.dy_km + f.vy_km_s * elapsed;
    const rz = f.dz_km + f.vz_km_s * elapsed;
    const r = Math.hypot(rx, ry, rz);
    if (r > maxRadius) maxRadius = r;
  }

  return {
    fragmentCount: fragments.length,
    elapsedPostImpactSeconds: elapsed,
    maxDispersionRadiusKm: maxRadius,
    meanDispersionSpeedKmS: fragments.length > 0 ? sumSpeed / fragments.length : 0,
    modelNote:
      'Representative seeded linear dispersion model valid only for short local post-impact playback (<= 600 s); not a calibrated breakup or long-term debris forecast.',
  };
}
