import { useMemo } from 'react';
import { AlertTriangle, ChevronLeft, ChevronRight, Crosshair, X } from 'lucide-react';
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Badge, Button } from '@/components/ui/primitives';
import {
  computeEstimatedApsisKm,
  formatUtcTimestamp,
  interpolateTrajectorySample,
  isValidGeographicPosition,
} from '@/lib/coordinates';
import { useMissionControl } from '@/state/missionControlContext';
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
}

export function TelemetrySidebar({
  selectedRecord,
  batchPosition,
  singlePosition,
  singlePositionError,
  trajectory,
  trajectoryLoading,
  trajectoryError,
}: TelemetrySidebarProps) {
  const {
    rightPanelOpen,
    setRightPanelOpen,
    selectedNoradId,
    selectSatellite,
    clockMode,
    simulationTimeMs,
    trackSelected,
    setTrackSelected,
  } = useMissionControl();

  const activeSingleOrBatch = singlePosition ?? batchPosition;

  const playbackSample = useMemo(() => {
    if (clockMode !== 'playback' || !trajectory || trajectory.norad_cat_id !== selectedNoradId) {
      return null;
    }
    return interpolateTrajectorySample(trajectory.trajectory, simulationTimeMs, trajectory.step_seconds);
  }, [clockMode, trajectory, selectedNoradId, simulationTimeMs]);

  const effectiveGeo = playbackSample?.geographic ?? activeSingleOrBatch?.geographic ?? null;
  const geoValid = isValidGeographicPosition(effectiveGeo);
  const effectiveSpeed = playbackSample?.speedKmS ?? activeSingleOrBatch?.velocity.speed_km_s ?? null;
  const apsis = useMemo(
    () => computeEstimatedApsisKm(selectedRecord?.mean_motion, selectedRecord?.eccentricity),
    [selectedRecord?.mean_motion, selectedRecord?.eccentricity],
  );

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
        altitudeKm: Number(s.geographic.altitude_km.toFixed(2)),
      }));
  }, [trajectory, selectedNoradId]);

  if (!rightPanelOpen) {
    return (
      <aside className="flex flex-col items-center border-l border-slate-800/90 bg-[#070d1d] py-2 px-1">
        <Button
          size="icon"
          variant="ghost"
          onClick={() => setRightPanelOpen(true)}
          aria-label="Open telemetry panel"
          title="Open telemetry panel"
        >
          <ChevronLeft className="h-4 w-4" />
        </Button>
      </aside>
    );
  }

  return (
    <aside
      aria-label="Selected Object Telemetry"
      className="flex w-full md:w-80 lg:w-96 shrink-0 flex-col border-t md:border-t-0 md:border-l border-slate-800/90 bg-[#070d1d] min-h-0 max-h-80 md:max-h-none"
    >
      <div className="flex items-center justify-between border-b border-slate-800/80 px-3 py-2">
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">Telemetry</h2>
          <p className="text-[10px] text-slate-400">Authoritative SGP4 / OMM state</p>
        </div>
        <div className="flex items-center gap-1">
          {selectedNoradId !== null ? (
            <>
              <Button
                size="sm"
                variant={trackSelected ? 'primary' : 'default'}
                onClick={() => setTrackSelected(!trackSelected)}
                title="Track selected object"
              >
                <Crosshair className="h-3 w-3" />
                <span>{trackSelected ? 'Tracking' : 'Track'}</span>
              </Button>
              <Button
                size="icon"
                variant="ghost"
                onClick={() => selectSatellite(null)}
                aria-label="Clear selection"
                title="Clear selection"
              >
                <X className="h-3.5 w-3.5" />
              </Button>
            </>
          ) : null}
          <Button
            size="icon"
            variant="ghost"
            onClick={() => setRightPanelOpen(false)}
            aria-label="Collapse telemetry panel"
            title="Collapse telemetry panel"
          >
            <ChevronRight className="h-4 w-4" />
          </Button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-3">
        {selectedNoradId === null ? (
          <div className="rounded border border-slate-800 bg-slate-950/60 p-3 text-xs text-slate-400">
            Select an object from the 3D globe or catalog list to inspect authoritative telemetry and predicted trajectory.
          </div>
        ) : (
          <>
            <div className="rounded border border-slate-800/90 bg-slate-950/75 p-2.5 space-y-1.5">
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="truncate text-sm font-semibold text-slate-100">
                    {selectedRecord?.object_name ?? activeSingleOrBatch?.object_name ?? `NORAD ${selectedNoradId}`}
                  </div>
                  <div className="font-mono text-[11px] text-cyan-300 tabular-nums">
                    NORAD {selectedNoradId}
                    {selectedRecord?.object_id ? ` · ${selectedRecord.object_id}` : ''}
                  </div>
                </div>
                <Badge tone="cyan">{selectedRecord?.category ?? activeSingleOrBatch?.category ?? 'unknown'}</Badge>
              </div>
              <div className="flex flex-wrap items-center gap-1.5 pt-1">
                <Badge tone={selectedRecord?.skyfield_valid ? 'emerald' : 'amber'}>
                  {selectedRecord ? (selectedRecord.skyfield_valid ? 'SGP4 Valid' : 'Propagation Invalid') : 'Unverified'}
                </Badge>
                <Badge tone={activeSingleOrBatch?.freshness === 'fresh' ? 'cyan' : 'amber'}>
                  {activeSingleOrBatch?.freshness ?? selectedRecord?.freshness ?? 'unknown'}
                </Badge>
                {playbackSample?.isInterpolated ? <Badge tone="blue">Interpolated Vis</Badge> : null}
              </div>
            </div>

            {singlePositionError ? (
              <div className="flex items-start gap-2 rounded border border-red-500/40 bg-red-950/30 p-2 text-[11px] text-red-200">
                <AlertTriangle className="h-4 w-4 shrink-0 text-red-400" />
                <span>Position request error: {singlePositionError}</span>
              </div>
            ) : null}

            <section className="space-y-1.5">
              <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                Propagated Geographic State (WGS84)
              </h3>
              <div className="grid grid-cols-3 gap-1.5 text-[11px] tabular-nums">
                <div className="rounded border border-slate-800 bg-slate-950/70 p-2">
                  <div className="text-[10px] text-slate-400">Latitude</div>
                  <div className="font-mono font-medium text-slate-100">
                    {geoValid && effectiveGeo ? `${effectiveGeo.latitude_deg.toFixed(3)}°` : 'Unavailable'}
                  </div>
                </div>
                <div className="rounded border border-slate-800 bg-slate-950/70 p-2">
                  <div className="text-[10px] text-slate-400">Longitude</div>
                  <div className="font-mono font-medium text-slate-100">
                    {geoValid && effectiveGeo ? `${effectiveGeo.longitude_deg.toFixed(3)}°` : 'Unavailable'}
                  </div>
                </div>
                <div className="rounded border border-slate-800 bg-slate-950/70 p-2">
                  <div className="text-[10px] text-slate-400">WGS84 Alt</div>
                  <div className="font-mono font-medium text-cyan-300">
                    {geoValid && effectiveGeo ? `${effectiveGeo.altitude_km.toFixed(2)} km` : 'Unavailable'}
                  </div>
                </div>
              </div>
            </section>

            <section className="space-y-1.5">
              <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                Kinematics &amp; Orbital Elements
              </h3>
              <dl className="grid grid-cols-2 gap-x-3 gap-y-1.5 rounded border border-slate-800 bg-slate-950/70 p-2.5 text-[11px] tabular-nums">
                <div>
                  <dt className="text-[10px] text-slate-400">GCRS Speed</dt>
                  <dd className="font-mono text-slate-100">
                    {effectiveSpeed !== null ? `${effectiveSpeed.toFixed(4)} km/s` : 'Unavailable'}
                  </dd>
                </div>
                <div>
                  <dt className="text-[10px] text-slate-400">Inclination</dt>
                  <dd className="font-mono text-slate-100">
                    {selectedRecord?.inclination !== null && selectedRecord?.inclination !== undefined
                      ? `${selectedRecord.inclination.toFixed(3)}°`
                      : 'Unavailable'}
                  </dd>
                </div>
                <div>
                  <dt className="text-[10px] text-slate-400">Est. Perigee (2-Body)</dt>
                  <dd className="font-mono text-slate-200">
                    {apsis ? `${apsis.perigeeAltitudeKm.toFixed(1)} km` : 'Unavailable'}
                  </dd>
                </div>
                <div>
                  <dt className="text-[10px] text-slate-400">Est. Apogee (2-Body)</dt>
                  <dd className="font-mono text-slate-200">
                    {apsis ? `${apsis.apogeeAltitudeKm.toFixed(1)} km` : 'Unavailable'}
                  </dd>
                </div>
              </dl>
              <p className="text-[10px] text-slate-500">
                Estimated perigee/apogee are two-body Keplerian values from OMM mean motion and eccentricity, separate from propagated WGS84 altitude.
              </p>
            </section>

            <section className="space-y-1.5">
              <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                Timestamps &amp; Provenance
              </h3>
              <dl className="space-y-1 rounded border border-slate-800 bg-slate-950/70 p-2.5 text-[10px] tabular-nums">
                <div className="flex justify-between gap-2">
                  <dt className="text-slate-400">Orbital Epoch</dt>
                  <dd className="font-mono text-slate-200">{formatUtcTimestamp(selectedRecord?.epoch ?? activeSingleOrBatch?.orbital_epoch)}</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-slate-400">Catalog Retrieved</dt>
                  <dd className="font-mono text-slate-200">{formatUtcTimestamp(selectedRecord?.retrieved_at ?? activeSingleOrBatch?.retrieved_at)}</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-slate-400">Pos Calculated</dt>
                  <dd className="font-mono text-slate-200">{formatUtcTimestamp(activeSingleOrBatch?.calculation_timestamp_utc)}</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-slate-400">Simulation Clock</dt>
                  <dd className="font-mono text-cyan-300">{formatUtcTimestamp(simulationTimeMs)}</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-slate-400">Source / Model</dt>
                  <dd className="font-mono text-slate-300">
                    {selectedRecord?.source_provider ?? 'celestrak'} / {singlePosition?.propagation_model ?? 'SGP4 (Skyfield)'}
                  </dd>
                </div>
              </dl>
            </section>

            <section className="space-y-1.5">
              <div className="flex items-center justify-between">
                <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  Predicted WGS84 Altitude Profile
                </h3>
                {trajectory ? (
                  <span className="text-[10px] font-mono text-slate-400 tabular-nums">
                    {trajectory.successful_samples}/{trajectory.requested_samples} samples
                  </span>
                ) : null}
              </div>
              {trajectoryError ? (
                <div className="rounded border border-amber-500/40 bg-amber-950/25 p-2 text-[10px] text-amber-200">
                  Trajectory unavailable: {trajectoryError}
                </div>
              ) : trajectoryLoading && chartData.length === 0 ? (
                <div className="rounded border border-slate-800 bg-slate-950/60 p-3 text-[11px] text-slate-400">
                  Loading SGP4 trajectory samples...
                </div>
              ) : chartData.length > 0 ? (
                <div className="h-32 w-full rounded border border-slate-800 bg-slate-950/75 p-1.5">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData} margin={{ top: 4, right: 8, left: -18, bottom: 0 }}>
                      <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                      <XAxis dataKey="time" tick={{ fontSize: 9, fill: '#94a3b8' }} minTickGap={18} />
                      <YAxis
                        domain={['auto', 'auto']}
                        tick={{ fontSize: 9, fill: '#94a3b8' }}
                        tickFormatter={(v: number) => `${Math.round(v)}`}
                      />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0f172a',
                          borderColor: '#334155',
                          fontSize: '11px',
                          color: '#e2e8f0',
                        }}
                        formatter={(value) => [`${value ?? '—'} km`, 'WGS84 Alt']}
                      />
                      <Line
                        type="monotone"
                        dataKey="altitudeKm"
                        stroke="#22d3ee"
                        strokeWidth={1.5}
                        dot={false}
                        isAnimationActive={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="rounded border border-slate-800 bg-slate-950/60 p-2 text-[11px] text-slate-400">
                  No valid trajectory samples available.
                </div>
              )}
              <p className="text-[10px] text-slate-500">
                Model-derived SGP4 prediction (not an observed telemetry path or guaranteed future position).
              </p>
            </section>
          </>
        )}
      </div>
    </aside>
  );
}
