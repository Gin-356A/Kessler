import { ComputePanel } from './ComputePanel';
import React, { useMemo } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import {
  AlertTriangle,
  Crosshair,
  Navigation,
  X,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  InclinationCompass,
  OrbitShapeDiagram,
  OrbitalAltitudeGauge,
} from '@/components/telemetry/OrbitalInstruments';
import { MOTION_EASE } from '@/components/ui/motion';
import { Badge, Button, Select } from '@/components/ui/primitives';
import { DAYLIGHT } from '@/lib/airglow';
import {
  computeEstimatedApsisKm,
  formatCategoryLabel,
  formatUtcTimestamp,
  isValidGeographicPosition,
  resolveTrajectorySampleForClock,
} from '@/lib/coordinates';
import { cn } from '@/lib/utils';
import {
  type TrajectoryDurationHours,
  useMissionControl,
} from '@/state/missionControlContext';
import type {
  OrbitPredictionResponse,
  OrbitalPosition,
  SatelliteRecord,
  SingleOrbitPositionResponse,
} from '@/types/api';

interface TelemetrySidebarProps {
  selectedRecord: SatelliteRecord | undefined;
  batchPosition: OrbitalPosition | undefined;
  singlePosition: SingleOrbitPositionResponse | undefined;
  singlePositionError: string | null;
  trajectory: OrbitPredictionResponse | undefined;
  trajectoryLoading: boolean;
  trajectoryError: string | null;
  widthPx?: number;
  onWidthChange?: (next: number) => void;
  mobileSheetOpen?: boolean;
  onCloseMobileSheet?: () => void;
}

export function TelemetrySidebar({
  selectedRecord,
  batchPosition,
  singlePosition,
  singlePositionError,
  trajectory,
  trajectoryLoading,
  trajectoryError,
  widthPx = 384,
  onWidthChange,
  mobileSheetOpen = false,
  onCloseMobileSheet,
}: TelemetrySidebarProps) {
  const {
    rightPanelOpen,
    setRightPanelOpen,
    selectedNoradId,
    selectSatellite,
    clearSelection,
    clockMode,
    simulationTimeMs,
    seekSimulationTime,
    trackSelected,
    setTrackSelected,
    triggerFlyTo,
    trajectoryDurationHours,
    setTrajectoryDurationHours,
    setActiveTab,
  } = useMissionControl();

  const prefersReduced = useReducedMotion();
  const activeSingleOrBatch = singlePosition ?? batchPosition;

  const playbackSample = useMemo(
    () => resolveTrajectorySampleForClock(trajectory, selectedNoradId, clockMode, simulationTimeMs),
    [clockMode, trajectory, selectedNoradId, simulationTimeMs],
  );

  const effectiveGeo = playbackSample?.geographic ?? activeSingleOrBatch?.geographic ?? null;
  const geoValid = isValidGeographicPosition(effectiveGeo);
  const effectiveSpeed = playbackSample?.speedKmS ?? activeSingleOrBatch?.velocity.speed_km_s ?? null;
  const effectivePosVec = activeSingleOrBatch?.position ?? null;
  const effectiveVelVec = activeSingleOrBatch?.velocity ?? null;
  const apsis = useMemo(
    () => computeEstimatedApsisKm(selectedRecord?.mean_motion, selectedRecord?.eccentricity),
    [selectedRecord?.mean_motion, selectedRecord?.eccentricity],
  );

  const groundTrackPoints = useMemo(() => {
    if (!trajectory || trajectory.norad_cat_id !== selectedNoradId) return [];
    const stride = Math.max(1, Math.floor(trajectory.trajectory.length / 80));
    return trajectory.trajectory
      .filter((_, idx) => idx % stride === 0)
      .filter((s) => isValidGeographicPosition(s.geographic))
      .map((s) => ({
        latitudeDeg: s.geographic.latitude_deg,
        longitudeDeg: s.geographic.longitude_deg,
      }));
  }, [trajectory, selectedNoradId]);

  const chartData = useMemo(() => {
    if (!trajectory || trajectory.norad_cat_id !== selectedNoradId || trajectory.trajectory.length === 0) {
      return [];
    }
    const stride = Math.max(1, Math.floor(trajectory.trajectory.length / 60));
    return trajectory.trajectory
      .filter((_, idx) => idx % stride === 0)
      .filter((s) => isValidGeographicPosition(s.geographic))
      .map((s) => ({
        time: s.timestamp_utc.slice(11, 16),
        ms: Date.parse(s.timestamp_utc),
        altitudeKm: Number(s.geographic.altitude_km.toFixed(2)),
      }));
  }, [trajectory, selectedNoradId]);

  const activeChartIdx = useMemo(() => {
    if (chartData.length === 0) return 0;
    let bestIdx = 0;
    let minDiff = Math.abs(chartData[0]!.ms - simulationTimeMs);
    for (let i = 1; i < chartData.length; i += 1) {
      const diff = Math.abs(chartData[i]!.ms - simulationTimeMs);
      if (diff < minDiff) {
        minDiff = diff;
        bestIdx = i;
      }
    }
    return bestIdx;
  }, [chartData, simulationTimeMs]);

  const playbackChartTime =
    (clockMode === 'playback' || (clockMode === 'realtime' && playbackSample !== null)) &&
    chartData[activeChartIdx]
      ? chartData[activeChartIdx]!.time
      : null;

  const elementAgeDays =
    activeSingleOrBatch?.orbital_element_age_seconds !== null &&
    activeSingleOrBatch?.orbital_element_age_seconds !== undefined
      ? activeSingleOrBatch.orbital_element_age_seconds / 86400
      : null;

  const periodMinutes =
    selectedRecord?.mean_motion && selectedRecord.mean_motion > 0
      ? 1440 / selectedRecord.mean_motion
      : null;

  const categoryText = formatCategoryLabel(selectedRecord?.category ?? activeSingleOrBatch?.category);

  const startResize = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!onWidthChange) return;
    e.preventDefault();
    const startX = e.clientX;
    const startW = widthPx;
    const onMove = (ev: PointerEvent) => {
      const clamped = Math.min(480, Math.max(360, startW + (startX - ev.clientX)));
      onWidthChange(clamped);
    };
    const onUp = () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  };

  // Only show inspector when an object is selected (opens smoothly from selection)
  if (selectedNoradId === null || (!rightPanelOpen && !mobileSheetOpen)) {
    return null;
  }

  return (
    <motion.aside
      aria-label="Selected object inspector"
      initial={prefersReduced ? false : { opacity: 0, x: 18 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ duration: 0.24, ease: MOTION_EASE }}
      style={typeof window !== 'undefined' && window.innerWidth >= 1024 ? { width: `${widthPx}px` } : undefined}
      className={cn(
        'glass-panel-dense pointer-events-auto shrink-0 flex-col rounded-2xl z-30 min-h-0 overflow-hidden',
        mobileSheetOpen
          ? 'fixed inset-x-3 bottom-20 max-h-[70dvh] w-auto max-w-full overflow-x-hidden flex lg:hidden'
          : 'hidden lg:flex lg:absolute lg:top-4 lg:right-4 lg:max-h-[calc(100%-32px)] lg:z-20',
      )}
    >
      {onWidthChange ? (
        <div
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize telemetry inspector"
          aria-valuenow={widthPx}
          aria-valuemin={360}
          aria-valuemax={480}
          tabIndex={0}
          onPointerDown={startResize}
          onKeyDown={(e) => {
            if (e.key === 'ArrowLeft') onWidthChange(Math.min(480, widthPx + 16));
            if (e.key === 'ArrowRight') onWidthChange(Math.max(360, widthPx - 16));
          }}
          className="hidden lg:block absolute top-0 left-0 bottom-0 w-1.5 cursor-col-resize hover:bg-[#0B1220]/25 transition-colors"
        />
      ) : null}

      {/* Full-width title row separated cleanly from action buttons (zero wrapping faults) */}
      <div className="flex items-start justify-between gap-3 border-b border-[#0B1220]/12 px-5 py-4">
        <div className="min-w-0 space-y-1">
          <div className="text-sm font-medium text-[#3B4558] whitespace-nowrap">
            Inspector
          </div>
          <h2 className="font-display text-xl font-semibold tracking-tight text-[#0B1220] leading-snug break-words">
            {selectedRecord?.object_name ?? activeSingleOrBatch?.object_name ?? `NORAD ${selectedNoradId}`}
          </h2>
          <div className="flex flex-wrap items-center gap-2 text-sm tabular-nums text-[#3B4558]">
            <span className="font-semibold text-[#946200]">{categoryText}</span>
            <span>NORAD {selectedNoradId}</span>
            {selectedRecord?.object_id ? <span>{selectedRecord.object_id}</span> : null}
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          <Button
            size="sm"
            variant="ghost"
            onClick={() => {
              if (mobileSheetOpen && onCloseMobileSheet) {
                onCloseMobileSheet();
              } else {
                setRightPanelOpen(false);
              }
            }}
            aria-label="Hide inspector panel"
            title="Hide inspector panel (keeps object selected)"
            className="px-2.5"
          >
            <span>Hide</span>
          </Button>
          <Button
            size="sm"
            variant="default"
            onClick={() => {
              clearSelection();
              if (mobileSheetOpen && onCloseMobileSheet) {
                onCloseMobileSheet();
              }
            }}
            aria-label="Unselect object"
            title="Unselect object so nothing is selected (Esc)"
            className="px-2.5"
          >
            <X className="h-4 w-4" aria-hidden="true" />
            <span>Unselect</span>
          </Button>
        </div>
      </div>

      <div className="scrollable-region flex-1 overflow-y-auto px-5 py-5 space-y-6">
        {singlePositionError ? (
          <div
            role="alert"
            className="space-y-3 rounded-xl border border-[#C81E4B]/30 bg-[#FFF1F4] p-4 text-sm text-[#A8163D]"
          >
            <div className="flex items-start gap-2.5">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <span>
                {selectedRecord
                  ? `Position unavailable: ${singlePositionError}`
                  : `NORAD #${selectedNoradId} is not present in the current catalog (${singlePositionError}).`}
              </span>
            </div>
            {!selectedRecord && selectedNoradId !== 25544 ? (
              <Button
                size="sm"
                variant="ink"
                onClick={() => selectSatellite(25544)}
                className="w-full"
              >
                Select ISS (#25544)
              </Button>
            ) : null}
          </div>
        ) : null}

        {/* Large Altitude & Orbital Speed Readings */}
        <section className="space-y-4 border-b border-[#0B1220]/12 pb-5">
          <div className="space-y-3">
            <div>
              <div className="text-sm font-medium text-[#3B4558]">Altitude (WGS84)</div>
              <div className="font-display text-3xl font-semibold tracking-tight text-[#946200] tabular-nums">
                {geoValid && effectiveGeo ? `${effectiveGeo.altitude_km.toFixed(1)} km` : '—'}
              </div>
            </div>
            <div>
              <div className="text-sm font-medium text-[#3B4558]">Orbital speed</div>
              <div className="font-display text-2xl font-semibold tracking-tight text-[#0B1220] tabular-nums">
                {effectiveSpeed !== null ? `${effectiveSpeed.toFixed(3)} km/s` : '—'}
              </div>
            </div>
          </div>

          <OrbitalAltitudeGauge
            altitudeKm={geoValid && effectiveGeo ? effectiveGeo.altitude_km : null}
            speedKmS={effectiveSpeed}
            perigeeKm={apsis?.perigeeAltitudeKm ?? null}
            apogeeKm={apsis?.apogeeAltitudeKm ?? null}
          />

          <div className="flex flex-wrap items-center gap-2">
            <Badge tone={selectedRecord?.skyfield_valid ? 'mint' : 'amber'}>
              {selectedRecord ? (selectedRecord.skyfield_valid ? 'SGP4 Valid' : 'Invalid OMM') : 'Unverified'}
            </Badge>
            <Badge tone={activeSingleOrBatch?.freshness === 'fresh' ? 'periwinkle' : 'amber'}>
              {activeSingleOrBatch?.freshness ?? selectedRecord?.freshness ?? 'unknown'}
            </Badge>
            {elementAgeDays !== null && elementAgeDays > 7 ? (
              <Badge tone="amber">{elementAgeDays.toFixed(1)}d old</Badge>
            ) : null}
            {playbackSample?.isInterpolated ? <Badge tone="periwinkle">Interpolated</Badge> : null}
          </div>
        </section>

        {/* Camera & Navigation Actions */}
        <section className="space-y-2.5 border-b border-[#0B1220]/12 pb-5">
          <div className="flex flex-wrap gap-2">
            <Button
              size="sm"
              variant={trackSelected ? 'activeGlass' : 'default'}
              onClick={() => setTrackSelected(!trackSelected)}
              aria-pressed={trackSelected}
              className="flex-1"
            >
              <Crosshair className="h-4 w-4" aria-hidden="true" />
              <span>{trackSelected ? 'Tracking' : 'Track'}</span>
            </Button>
            <Button size="sm" variant="default" onClick={triggerFlyTo} className="flex-1">
              <Navigation className="h-4 w-4" aria-hidden="true" />
              <span>Focus</span>
            </Button>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button
              size="sm"
              variant="default"
              onClick={() => {
                setActiveTab('conjunctions');
                window.scrollTo({ top: 0, behavior: 'smooth' });
              }}
              className="flex-1"
            >
              Screen conjunctions
            </Button>
            <Button
              size="sm"
              variant="default"
              onClick={() => {
                setActiveTab('flight-director');
                window.scrollTo({ top: 0, behavior: 'smooth' });
              }}
              className="flex-1"
            >
              Ask Kessler Intelligence
            </Button>
          </div>
        </section>

        {/* Position & Inclination Compass (each value sits cleanly on its own line) */}
        <section className="space-y-4 border-b border-[#0B1220]/12 pb-5">
          <h3 className="text-base font-semibold text-[#0B1220] whitespace-nowrap">Position and inclination</h3>
          <InclinationCompass
            inclinationDeg={selectedRecord?.inclination ?? null}
            latitudeDeg={geoValid && effectiveGeo ? effectiveGeo.latitude_deg : null}
            longitudeDeg={geoValid && effectiveGeo ? effectiveGeo.longitude_deg : null}
            groundTrack={groundTrackPoints}
          />
        </section>

        {/* Orbit Shape */}
        <section className="space-y-3 border-b border-[#0B1220]/12 pb-5">
          <h3 className="text-base font-semibold text-[#0B1220] whitespace-nowrap">Orbit shape (2-Body)</h3>
          <OrbitShapeDiagram
            eccentricity={selectedRecord?.eccentricity ?? null}
            perigeeKm={apsis?.perigeeAltitudeKm ?? null}
            apogeeKm={apsis?.apogeeAltitudeKm ?? null}
            periodMinutes={periodMinutes}
          />

          <details className="pt-1 text-sm tabular-nums">
            <summary className="cursor-pointer font-medium text-[#3B4558] hover:text-[#0B1220]">
              GCRS state vectors and OMM elements
            </summary>
            <dl className="mt-3 space-y-2 border-l-2 border-[#0B1220]/25 pl-3 text-[#0B1220]">
              <div className="flex justify-between gap-2">
                <dt className="text-[#3B4558]">Mean motion</dt>
                <dd>{selectedRecord?.mean_motion ? `${selectedRecord.mean_motion.toFixed(3)} rev/d` : '—'}</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-[#3B4558]">BSTAR drag</dt>
                <dd>{selectedRecord?.bstar !== null && selectedRecord?.bstar !== undefined ? selectedRecord.bstar.toExponential(2) : '—'}</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-[#3B4558]">RAAN</dt>
                <dd>{selectedRecord?.ra_of_asc_node !== null && selectedRecord?.ra_of_asc_node !== undefined ? `${selectedRecord.ra_of_asc_node.toFixed(2)}°` : '—'}</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-[#3B4558]">Arg pericenter</dt>
                <dd>{selectedRecord?.arg_of_pericenter !== null && selectedRecord?.arg_of_pericenter !== undefined ? `${selectedRecord.arg_of_pericenter.toFixed(2)}°` : '—'}</dd>
              </div>
              <div>
                <dt className="text-[#3B4558]">GCRS position (km)</dt>
                <dd className="font-data-mono text-sm">
                  {effectivePosVec
                    ? `[${effectivePosVec.x_km.toFixed(2)}, ${effectivePosVec.y_km.toFixed(2)}, ${effectivePosVec.z_km.toFixed(2)}]`
                    : '—'}
                </dd>
              </div>
              <div>
                <dt className="text-[#3B4558]">GCRS velocity (km/s)</dt>
                <dd className="font-data-mono text-sm">
                  {effectiveVelVec
                    ? `[${effectiveVelVec.vx_km_s.toFixed(4)}, ${effectiveVelVec.vy_km_s.toFixed(4)}, ${effectiveVelVec.vz_km_s.toFixed(4)}]`
                    : '—'}
                </dd>
              </div>
            </dl>
          </details>
        </section>

        {/* Altitude Horizon Scrubber Chart */}
        <section className="space-y-3 border-b border-[#0B1220]/12 pb-5">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-base font-semibold text-[#0B1220]">Altitude trajectory</h3>
            <div className="flex items-center gap-2">
              <label htmlFor="trajectory-horizon" className="visually-hidden">
                Trajectory prediction horizon
              </label>
              <Select
                id="trajectory-horizon"
                value={trajectoryDurationHours}
                onChange={(e) => setTrajectoryDurationHours(Number(e.target.value) as TrajectoryDurationHours)}
                className="min-h-10 h-10 px-2.5 text-sm"
              >
                <option value={2}>2 hours</option>
                <option value={4}>4 hours</option>
                <option value={12}>12 hours</option>
                <option value={24}>24 hours</option>
              </Select>
            </div>
          </div>

          {trajectoryError ? (
            <div className="text-sm font-medium text-[#946200]">Trajectory unavailable: {trajectoryError}</div>
          ) : trajectoryLoading && chartData.length === 0 ? (
            <div className="py-4 text-sm text-[#3B4558]">Computing SGP4 trajectory...</div>
          ) : chartData.length > 0 ? (
            <div className="space-y-2">
              <div className="h-36 w-full pt-1 cursor-ew-resize">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart
                    data={chartData}
                    margin={{ top: 4, right: 6, left: -10, bottom: 0 }}
                    onClick={(state) => {
                      const raw = state?.activeTooltipIndex;
                      const idx = typeof raw === 'number' ? raw : raw !== undefined && raw !== null ? Number(raw) : -1;
                      const pt = Number.isInteger(idx) && idx >= 0 ? chartData[idx] : undefined;
                      if (pt && Number.isFinite(pt.ms)) {
                        seekSimulationTime(pt.ms);
                      }
                    }}
                    onMouseMove={(state) => {
                      if (!state?.isTooltipActive) return;
                      const raw = state.activeTooltipIndex;
                      const idx = typeof raw === 'number' ? raw : raw !== undefined && raw !== null ? Number(raw) : -1;
                      const pt = Number.isInteger(idx) && idx >= 0 ? chartData[idx] : undefined;
                      if (pt && Number.isFinite(pt.ms)) {
                        seekSimulationTime(pt.ms);
                      }
                    }}
                  >
                    <defs>
                      <linearGradient id="daylightAltFill" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor={DAYLIGHT.text} stopOpacity={0.18} />
                        <stop offset="95%" stopColor={DAYLIGHT.text} stopOpacity={0.02} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid stroke="rgba(11, 18, 32, 0.1)" strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="time" tick={{ fontSize: 14, fill: DAYLIGHT.secondary }} minTickGap={26} axisLine={false} tickLine={false} />
                    <YAxis
                      domain={['auto', 'auto']}
                      tick={{ fontSize: 14, fill: DAYLIGHT.secondary }}
                      tickFormatter={(v: number) => `${Math.round(v)}`}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: DAYLIGHT.surface,
                        borderColor: 'rgba(11, 18, 32, 0.2)',
                        borderRadius: '10px',
                        fontSize: '14px',
                        color: DAYLIGHT.text,
                      }}
                      formatter={(value) => [`${value ?? '—'} km`, 'WGS84 Alt']}
                    />
                    {playbackChartTime ? (
                      <ReferenceLine x={playbackChartTime} stroke={DAYLIGHT.gold} strokeDasharray="3 3" strokeWidth={1.8} />
                    ) : null}
                    <Area
                      type="monotone"
                      dataKey="altitudeKm"
                      stroke={DAYLIGHT.text}
                      strokeWidth={2}
                      fill="url(#daylightAltFill)"
                      isAnimationActive={false}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
              <div className="min-h-12 flex items-center gap-3">
                <label htmlFor="altitude-scrub-slider" className="visually-hidden">
                  Scrub altitude trajectory on globe
                </label>
                <input
                  id="altitude-scrub-slider"
                  type="range"
                  min={0}
                  max={Math.max(0, chartData.length - 1)}
                  step={1}
                  value={activeChartIdx}
                  onChange={(e) => {
                    const pt = chartData[Number(e.target.value)];
                    if (pt && Number.isFinite(pt.ms)) {
                      seekSimulationTime(pt.ms);
                    }
                  }}
                  className="w-full accent-[#0B1220] cursor-pointer"
                />
                <span className="shrink-0 text-sm font-semibold text-[#946200] tabular-nums">
                  {chartData[activeChartIdx]?.time ?? '--:--'} UTC
                </span>
              </div>
            </div>
          ) : (
            <div className="text-sm text-[#3B4558]">No valid trajectory samples available.</div>
          )}
          <p className="text-sm text-[#3B4558]">
            Scrub the curve to advance the spacecraft position on the globe.
          </p>
        </section>

        <ComputePanel />

        {/* Provenance */}
        <section className="space-y-2">
          <h3 className="text-base font-semibold text-[#0B1220]">Provenance</h3>
          <dl className="space-y-2 text-sm tabular-nums">
            <div className="flex justify-between gap-2">
              <dt className="text-[#3B4558]">Orbital epoch</dt>
              <dd className="font-medium text-[#0B1220]">{formatUtcTimestamp(selectedRecord?.epoch ?? activeSingleOrBatch?.orbital_epoch)}</dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt className="text-[#3B4558]">Retrieved UTC</dt>
              <dd className="font-medium text-[#0B1220]">{formatUtcTimestamp(selectedRecord?.retrieved_at ?? activeSingleOrBatch?.retrieved_at)}</dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt className="text-[#3B4558]">Element age</dt>
              <dd className="font-medium text-[#0B1220]">
                {elementAgeDays !== null ? `${elementAgeDays.toFixed(2)} days` : '—'}
              </dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt className="text-[#3B4558]">Source and model</dt>
              <dd className="text-[#3B4558]">
                {selectedRecord?.source_provider ?? 'celestrak'} / {singlePosition?.propagation_model ?? 'SGP4'}
              </dd>
            </div>
          </dl>
        </section>
      </div>
    </motion.aside>
  );
}
