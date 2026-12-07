import { useMemo } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { DAYLIGHT, AIRGLOW_RISK } from '@/lib/airglow';

/**
 * Daylight altitude & orbital speed gauge with generous SVG bounds so labels never overlap arcs.
 */
export function OrbitalAltitudeGauge({
  altitudeKm,
  speedKmS,
  perigeeKm,
  apogeeKm,
}: {
  altitudeKm: number | null;
  speedKmS: number | null;
  perigeeKm?: number | null;
  apogeeKm?: number | null;
}) {
  const prefersReduced = useReducedMotion();

  const maxAlt = 1400;
  const minAlt = 160;
  const clampedAlt = altitudeKm !== null ? Math.min(maxAlt, Math.max(minAlt, altitudeKm)) : null;
  const ratio = clampedAlt !== null ? (clampedAlt - minAlt) / (maxAlt - minAlt) : 0;

  const startAngleDeg = -170;
  const endAngleDeg = -10;
  const spanDeg = endAngleDeg - startAngleDeg;
  const needleAngleDeg = startAngleDeg + ratio * spanDeg;

  const cx = 140;
  const cy = 110;

  const toXY = (deg: number, r: number) => {
    const rad = (deg * Math.PI) / 180;
    return {
      x: cx + r * Math.cos(rad),
      y: cy + r * Math.sin(rad),
    };
  };

  const arcPath = (fromDeg: number, toDeg: number, r: number) => {
    const start = toXY(fromDeg, r);
    const end = toXY(toDeg, r);
    const largeArc = Math.abs(toDeg - fromDeg) > 180 ? 1 : 0;
    return `M ${start.x.toFixed(1)} ${start.y.toFixed(1)} A ${r} ${r} 0 ${largeArc} 1 ${end.x.toFixed(1)} ${end.y.toFixed(1)}`;
  };

  const needlePt = toXY(needleAngleDeg, 84);
  const perigeeRatio = perigeeKm ? Math.min(1, Math.max(0, (perigeeKm - minAlt) / (maxAlt - minAlt))) : null;
  const apogeeRatio = apogeeKm ? Math.min(1, Math.max(0, (apogeeKm - minAlt) / (maxAlt - minAlt))) : null;
  const perigeePt = perigeeRatio !== null ? toXY(startAngleDeg + perigeeRatio * spanDeg, 94) : null;
  const apogeePt = apogeeRatio !== null ? toXY(startAngleDeg + apogeeRatio * spanDeg, 94) : null;

  const speedPct = speedKmS !== null ? Math.min(1, Math.max(0, (speedKmS - 6.5) / 2.0)) : 0;
  const speedEndDeg = startAngleDeg + speedPct * spanDeg;

  return (
    <div className="space-y-3">
      <svg viewBox="0 0 280 144" className="w-full max-w-[280px] mx-auto block overflow-visible" aria-hidden="true">
        <defs>
          <linearGradient id="daylightAltArc" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor={DAYLIGHT.cobalt} />
            <stop offset="55%" stopColor={DAYLIGHT.primaryAction} />
            <stop offset="100%" stopColor={DAYLIGHT.gold} />
          </linearGradient>
        </defs>

        <path
          d="M 62 114 Q 140 76 218 114"
          fill="rgba(220, 230, 242, 0.45)"
          stroke="rgba(11, 18, 32, 0.22)"
          strokeWidth="1.2"
        />

        {/* Velocity inner arc */}
        <path
          d={arcPath(startAngleDeg, endAngleDeg, 62)}
          fill="none"
          stroke="rgba(11, 18, 32, 0.14)"
          strokeWidth="3.2"
          strokeLinecap="round"
        />
        {speedKmS !== null ? (
          <motion.path
            d={arcPath(startAngleDeg, speedEndDeg, 62)}
            fill="none"
            stroke={DAYLIGHT.gold}
            strokeWidth="3.2"
            strokeLinecap="round"
            initial={prefersReduced ? false : { pathLength: 0 }}
            animate={{ pathLength: 1 }}
            transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
          />
        ) : null}

        {/* Altitude outer arc */}
        <path
          d={arcPath(startAngleDeg, endAngleDeg, 84)}
          fill="none"
          stroke="rgba(11, 18, 32, 0.14)"
          strokeWidth="5.5"
          strokeLinecap="round"
        />
        {clampedAlt !== null ? (
          <path
            d={arcPath(startAngleDeg, needleAngleDeg, 84)}
            fill="none"
            stroke="url(#daylightAltArc)"
            strokeWidth="5.5"
            strokeLinecap="round"
          />
        ) : null}

        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const p1 = toXY(startAngleDeg + t * spanDeg, 90);
          const p2 = toXY(startAngleDeg + t * spanDeg, 96);
          return (
            <line
              key={t}
              x1={p1.x}
              y1={p1.y}
              x2={p2.x}
              y2={p2.y}
              stroke="rgba(11, 18, 32, 0.42)"
              strokeWidth="1.2"
            />
          );
        })}

        {perigeePt ? <circle cx={perigeePt.x} cy={perigeePt.y} r="3.4" fill={DAYLIGHT.gold} /> : null}
        {apogeePt ? <circle cx={apogeePt.x} cy={apogeePt.y} r="3.4" fill={DAYLIGHT.cobalt} /> : null}

        {clampedAlt !== null ? (
          <g>
            <circle cx={needlePt.x} cy={needlePt.y} r="8" fill="rgba(11, 122, 92, 0.18)" />
            <circle cx={needlePt.x} cy={needlePt.y} r="4" fill="#FFFFFF" stroke={DAYLIGHT.primaryAction} strokeWidth="2.2" />
          </g>
        ) : null}

        <text x="12" y="136" fill={DAYLIGHT.secondary} fontSize="14" fontFamily="Instrument Sans, sans-serif">
          160 km
        </text>
        <text x="268" y="136" textAnchor="end" fill={DAYLIGHT.secondary} fontSize="14" fontFamily="Instrument Sans, sans-serif">
          1400 km
        </text>
      </svg>
    </div>
  );
}

/**
 * Inclination gyroscope & WGS84 ground-track mini chart (strictly non-wrapping label row).
 */
export function InclinationCompass({
  inclinationDeg,
  latitudeDeg,
  longitudeDeg,
  groundTrack = [],
}: {
  inclinationDeg: number | null;
  latitudeDeg: number | null;
  longitudeDeg: number | null;
  groundTrack?: ReadonlyArray<{ latitudeDeg: number; longitudeDeg: number }>;
}) {
  const prefersReduced = useReducedMotion();
  const tilt = inclinationDeg !== null && Number.isFinite(inclinationDeg) ? inclinationDeg : 0;

  const subX = longitudeDeg !== null ? ((longitudeDeg + 180) / 360) * 160 : null;
  const subY = latitudeDeg !== null ? ((90 - latitudeDeg) / 180) * 80 : null;

  const groundTrackPolylines = useMemo(() => {
    if (!groundTrack || groundTrack.length < 2) return [];
    const segs: string[] = [];
    let currentPts: string[] = [];
    let prevLon: number | null = null;
    for (const pt of groundTrack) {
      if (prevLon !== null && Math.abs(pt.longitudeDeg - prevLon) > 180) {
        if (currentPts.length >= 2) segs.push(currentPts.join(' '));
        currentPts = [];
      }
      const x = ((pt.longitudeDeg + 180) / 360) * 160;
      const y = ((90 - pt.latitudeDeg) / 180) * 80;
      currentPts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
      prevLon = pt.longitudeDeg;
    }
    if (currentPts.length >= 2) segs.push(currentPts.join(' '));
    return segs;
  }, [groundTrack]);

  return (
    <div className="space-y-4 tabular-nums">
      <div className="flex items-center justify-between gap-4">
        <div className="flex items-center gap-3.5 min-w-0">
          <svg viewBox="0 0 68 68" className="h-16 w-16 shrink-0" aria-hidden="true">
            <circle cx="34" cy="34" r="24" fill="rgba(11, 18, 32, 0.04)" stroke="rgba(11, 18, 32, 0.22)" strokeWidth="1" />
            <ellipse cx="34" cy="34" rx="28" ry="6" fill="none" stroke="rgba(11, 18, 32, 0.28)" strokeDasharray="2 2" strokeWidth="1" />
            <motion.ellipse
              cx="34"
              cy="34"
              rx="29"
              ry="7.5"
              fill="none"
              stroke={DAYLIGHT.text}
              strokeWidth="2"
              initial={prefersReduced ? false : { rotate: 0 }}
              animate={{ rotate: -tilt }}
              style={{ originX: '34px', originY: '34px' }}
              transition={{ type: 'spring', stiffness: 160, damping: 24 }}
            />
            <circle cx="34" cy="34" r="9.5" fill={DAYLIGHT.earthOcean} stroke={DAYLIGHT.cobalt} strokeWidth="1.4" />
          </svg>
          <div className="whitespace-nowrap">
            <div className="text-sm font-medium text-[#3B4558]">Inclination</div>
            <div className="font-display text-xl font-semibold text-[#0B1220]">
              {inclinationDeg !== null && Number.isFinite(inclinationDeg) ? `${inclinationDeg.toFixed(2)}°` : '—'}
            </div>
          </div>
        </div>

        <svg viewBox="0 0 160 80" className="w-40 h-20 shrink-0 rounded-lg border border-[#0B1220]/16 bg-[#FFFFFF]" aria-hidden="true">
          <line x1="0" y1="40" x2="160" y2="40" stroke="rgba(11, 18, 32, 0.2)" strokeDasharray="2 2" strokeWidth="0.9" />
          <line x1="80" y1="0" x2="80" y2="80" stroke="rgba(11, 18, 32, 0.16)" strokeDasharray="2 2" strokeWidth="0.9" />
          <line x1="0" y1="20" x2="160" y2="20" stroke="rgba(11, 18, 32, 0.08)" strokeWidth="0.8" />
          <line x1="0" y1="60" x2="160" y2="60" stroke="rgba(11, 18, 32, 0.08)" strokeWidth="0.8" />

          {groundTrackPolylines.map((pts, idx) => (
            <polyline
              key={idx}
              fill="none"
              stroke={DAYLIGHT.cobalt}
              strokeOpacity="0.78"
              strokeWidth="1.5"
              points={pts}
            />
          ))}

          {subX !== null && subY !== null ? (
            <g>
              <line x1={subX} y1="0" x2={subX} y2="80" stroke="rgba(11, 18, 32, 0.35)" strokeWidth="0.9" />
              <line x1="0" y1={subY} x2="160" y2={subY} stroke="rgba(11, 18, 32, 0.35)" strokeWidth="0.9" />
              <circle cx={subX} cy={subY} r="5.5" fill="rgba(148, 98, 0, 0.22)" />
              <circle cx={subX} cy={subY} r="2.8" fill={DAYLIGHT.gold} />
            </g>
          ) : null}
        </svg>
      </div>

      {/* Explicit single-value lines with clear spacing */}
      <dl className="space-y-1.5 text-sm">
        <div className="flex items-center justify-between gap-4">
          <dt className="text-[#3B4558]">Latitude</dt>
          <dd className="font-semibold text-[#0B1220]">{latitudeDeg !== null ? `${latitudeDeg.toFixed(2)}°` : '—'}</dd>
        </div>
        <div className="flex items-center justify-between gap-4">
          <dt className="text-[#3B4558]">Longitude</dt>
          <dd className="font-semibold text-[#0B1220]">{longitudeDeg !== null ? `${longitudeDeg.toFixed(2)}°` : '—'}</dd>
        </div>
      </dl>
    </div>
  );
}

/**
 * Eccentricity & apsis shape instrument comparing actual 2-body ellipse against circular reference.
 * Single-line per value, no boxes within boxes.
 */
export function OrbitShapeDiagram({
  eccentricity,
  perigeeKm,
  apogeeKm,
  periodMinutes,
}: {
  eccentricity: number | null;
  perigeeKm: number | null;
  apogeeKm: number | null;
  periodMinutes?: number | null;
}) {
  const e = eccentricity !== null && Number.isFinite(eccentricity) ? Math.min(0.65, Math.max(0, eccentricity)) : 0;
  const visualShift = e === 0 ? 0 : Math.min(14, 2.5 + e * 65);
  const rx = 38;
  const ry = Math.max(24, rx - visualShift * 0.45);

  return (
    <div className="space-y-3 tabular-nums">
      <div className="flex items-center gap-4">
        <svg viewBox="0 0 96 76" className="h-20 w-24 shrink-0" aria-hidden="true">
          <circle cx="48" cy="38" r={rx} fill="none" stroke="rgba(11, 18, 32, 0.22)" strokeDasharray="2 3" strokeWidth="1" />
          <ellipse
            cx={48 + visualShift * 0.45}
            cy="38"
            rx={rx}
            ry={ry}
            fill="rgba(220, 230, 242, 0.35)"
            stroke={DAYLIGHT.text}
            strokeWidth="1.6"
          />
          <circle cx="48" cy="38" r="10" fill={DAYLIGHT.earthOcean} stroke={DAYLIGHT.cobalt} strokeWidth="1.4" />
          <circle cx={48 + visualShift * 0.45 - rx} cy="38" r="3.2" fill={DAYLIGHT.gold} />
          <circle cx={48 + visualShift * 0.45 + rx} cy="38" r="3.2" fill={DAYLIGHT.cobalt} />
        </svg>

        <dl className="flex-1 min-w-0 space-y-1.5 text-sm">
          <div className="flex items-center justify-between gap-2">
            <dt className="text-[#3B4558]">Perigee</dt>
            <dd className="font-semibold text-[#946200]">
              {perigeeKm !== null ? `${perigeeKm.toFixed(1)} km` : '—'}
            </dd>
          </div>
          <div className="flex items-center justify-between gap-2">
            <dt className="text-[#3B4558]">Apogee</dt>
            <dd className="font-semibold text-[#2F4BC0]">
              {apogeeKm !== null ? `${apogeeKm.toFixed(1)} km` : '—'}
            </dd>
          </div>
          <div className="flex items-center justify-between gap-2">
            <dt className="text-[#3B4558]">Eccentricity</dt>
            <dd className="font-medium text-[#0B1220]">
              {eccentricity !== null ? eccentricity.toFixed(5) : '—'}
            </dd>
          </div>
          <div className="flex items-center justify-between gap-2">
            <dt className="text-[#3B4558]">Period</dt>
            <dd className="font-medium text-[#0B1220]">
              {periodMinutes != null && Number.isFinite(periodMinutes) ? `${periodMinutes.toFixed(1)} min` : '—'}
            </dd>
          </div>
        </dl>
      </div>
    </div>
  );
}

/**
 * Semicircular heuristic risk dial (0–100 index, never Pc) using Daylight risk tokens.
 */
export function RiskRadialDial({
  score,
  classification,
}: {
  score: number;
  classification: string;
}) {
  const clamped = Math.min(100, Math.max(0, score));
  const color =
    classification === 'CRITICAL'
      ? AIRGLOW_RISK.CRITICAL.color
      : classification === 'HIGH'
        ? AIRGLOW_RISK.HIGH.color
        : classification === 'MODERATE'
          ? AIRGLOW_RISK.MODERATE.color
          : AIRGLOW_RISK.LOW.color;

  const angleDeg = -180 + (clamped / 100) * 180;
  const rad = (angleDeg * Math.PI) / 180;
  const nx = 50 + 34 * Math.cos(rad);
  const ny = 52 + 34 * Math.sin(rad);

  return (
    <div className="flex items-center gap-4 tabular-nums">
      <svg viewBox="0 0 100 58" className="w-24 h-14 shrink-0" aria-hidden="true">
        <path
          d="M 12 52 A 38 38 0 0 1 88 52"
          fill="none"
          stroke="rgba(11, 18, 32, 0.14)"
          strokeWidth="6"
          strokeLinecap="round"
        />
        <path
          d={`M 12 52 A 38 38 0 0 1 ${(50 + 38 * Math.cos(rad)).toFixed(1)} ${(52 + 38 * Math.sin(rad)).toFixed(1)}`}
          fill="none"
          stroke={color}
          strokeWidth="6"
          strokeLinecap="round"
        />
        <line x1="50" y1="52" x2={nx} y2={ny} stroke={DAYLIGHT.text} strokeWidth="1.8" />
        <circle cx="50" cy="52" r="3" fill={color} />
      </svg>
      <div>
        <div className="text-sm font-medium text-[#3B4558]">Heuristic score</div>
        <div className="font-display text-2xl font-semibold" style={{ color }}>
          {clamped.toFixed(1)}
        </div>
        <div className="text-sm text-[#3B4558]">0–100 index (not Pc)</div>
      </div>
    </div>
  );
}

/**
 * RTN Vector Rose plotting Radial (R), Along-Track (T), and Cross-Track (N) burn direction.
 */
export function RtnVectorCompass({
  radialMS,
  alongTrackMS,
  crossTrackMS,
  magnitudeMS,
}: {
  radialMS: number;
  alongTrackMS: number;
  crossTrackMS: number;
  magnitudeMS: number;
}) {
  const scale = useMemo(() => {
    const m = Math.max(Math.abs(alongTrackMS), Math.abs(radialMS), Math.abs(crossTrackMS), 0.1);
    return 24 / m;
  }, [alongTrackMS, radialMS, crossTrackMS]);

  const vx = 44 + alongTrackMS * scale;
  const vy = 44 - radialMS * scale;

  return (
    <div className="flex flex-wrap items-center gap-5 tabular-nums">
      <svg viewBox="0 0 88 88" className="h-20 w-20 shrink-0" aria-hidden="true">
        <circle cx="44" cy="44" r="34" fill="rgba(11, 18, 32, 0.04)" stroke="rgba(11, 18, 32, 0.22)" strokeWidth="1" />
        <line x1="44" y1="8" x2="44" y2="80" stroke="rgba(11, 18, 32, 0.24)" strokeDasharray="2 2" strokeWidth="0.9" />
        <line x1="8" y1="44" x2="80" y2="44" stroke="rgba(11, 18, 32, 0.24)" strokeDasharray="2 2" strokeWidth="0.9" />
        <text x="44" y="13" textAnchor="middle" fill={DAYLIGHT.text} fontSize="12" fontWeight="600" fontFamily="Instrument Sans, sans-serif">+R</text>
        <text x="79" y="48" textAnchor="middle" fill={DAYLIGHT.text} fontSize="12" fontWeight="600" fontFamily="Instrument Sans, sans-serif">+T</text>
        <line x1="44" y1="44" x2={vx} y2={vy} stroke={DAYLIGHT.gold} strokeWidth="2.4" strokeLinecap="round" />
        <circle cx={vx} cy={vy} r="3.2" fill={DAYLIGHT.gold} />
        <circle cx="44" cy="44" r="2.4" fill={DAYLIGHT.text} />
      </svg>

      <div className="grid grid-cols-2 sm:grid-cols-4 flex-1 divide-x divide-[#0B1220]/12 text-sm">
        <div className="pr-3">
          <span className="block text-sm text-[#3B4558]">Magnitude |ΔV|</span>
          <span className="text-base font-semibold text-[#946200]">{magnitudeMS.toFixed(3)} m/s</span>
        </div>
        <div className="px-3">
          <span className="block text-sm text-[#3B4558]">Radial (R)</span>
          <span className="text-base font-semibold text-[#0B1220]">{radialMS.toFixed(4)} m/s</span>
        </div>
        <div className="px-3">
          <span className="block text-sm text-[#3B4558]">Along-track (T)</span>
          <span className="text-base font-semibold text-[#0B7A5C]">{alongTrackMS.toFixed(4)} m/s</span>
        </div>
        <div className="pl-3">
          <span className="block text-sm text-[#3B4558]">Cross-track (N)</span>
          <span className="text-base font-semibold text-[#2F4BC0]">{crossTrackMS.toFixed(4)} m/s</span>
        </div>
      </div>
    </div>
  );
}
