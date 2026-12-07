import { useMemo, useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { AlertTriangle, FileText, Printer, ShieldAlert } from 'lucide-react';
import { PageOrbitalBackdrop } from '@/components/ui/PageOrbitalBackdrop';
import { MOTION_EASE } from '@/components/ui/motion';
import { Badge, Button } from '@/components/ui/primitives';
import { formatUtcTimestamp } from '@/lib/coordinates';
import { useMissionControl } from '@/state/missionControlContext';
import type { SatelliteSummaryResponse } from '@/types/api';

export function ReportsView({ summary }: { summary?: SatelliteSummaryResponse }) {
  const {
    latestScreening,
    latestRiskByEventId,
    latestManeuverAssessment,
    latestManeuverSimulation,
    setActiveTab,
    datasetIdentity,
  } = useMissionControl();

  const prefersReduced = useReducedMotion();
  const [riskOnlyFilter, setRiskOnlyFilter] = useState(false);
  const [includeVectors, setIncludeVectors] = useState(true);

  const generatedUtc = useMemo(() => new Date().toISOString(), []);

  const filteredEvents = useMemo(() => {
    const evs = latestScreening?.events ?? [];
    if (!riskOnlyFilter) return evs;
    return evs.filter((ev) => {
      const level = latestRiskByEventId[ev.event_id]?.risk_classification;
      return level === 'CRITICAL' || level === 'HIGH' || level === 'MODERATE';
    });
  }, [latestScreening, latestRiskByEventId, riskOnlyFilter]);

  const hasAnyVerifiedData = Boolean(latestScreening || latestManeuverAssessment);

  if (!hasAnyVerifiedData) {
    return (
      <div id="main-workspace" className="relative flex flex-1 airglow-canvas items-center justify-center px-6 py-20">
        <PageOrbitalBackdrop variant="reports" />
        <div className="relative z-10 glass-panel rounded-2xl p-8 max-w-md text-center space-y-4">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl border border-[#0B1220]/16 bg-[#FFFFFF] text-[#0B1220]">
            <FileText className="h-5 w-5" aria-hidden="true" />
          </div>
          <h1 className="font-display text-2xl font-semibold text-[#0B1220]">
            No verified screening or maneuver results yet
          </h1>
          <p className="text-base leading-relaxed text-[#3B4558]">
            Reports assemble strictly from completed Conjunction screenings and Maneuver studies with no fabricated telemetry. Run a sweep first to generate a printable engineering dossier.
          </p>
          <div className="flex flex-wrap justify-center gap-2.5 pt-1">
            <Button variant="primary" size="md" onClick={() => setActiveTab('conjunctions')}>
              Open Conjunctions
            </Button>
            <Button variant="default" size="md" onClick={() => setActiveTab('maneuvers')}>
              Open Maneuvers
            </Button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div id="main-workspace" className="relative flex-1 airglow-canvas flex flex-col">
      <PageOrbitalBackdrop variant="reports" />

      <div className="relative z-10 mx-auto w-full max-w-[1600px] px-4 py-6 md:px-8 grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Screen-only Controls Sidebar */}
        <aside className="no-print lg:col-span-4 glass-panel rounded-2xl p-6 space-y-6 lg:sticky lg:top-20">
          <div className="space-y-2 border-b border-[#0B1220]/12 pb-5">
            <h1 className="font-display text-2xl font-semibold tracking-tight text-[#0B1220]">
              Verified Orbital Analysis Dossier
            </h1>
            <p className="text-base leading-relaxed text-[#3B4558]">
              Print-ready technical record compiled exclusively from active screening and maneuver outputs. Prints solid black on white paper.
            </p>
          </div>

          <dl className="divide-y divide-[#0B1220]/12 text-base tabular-nums">
            <div className="flex items-center justify-between py-2.5">
              <dt className="text-sm text-[#3B4558]">Screened crossings</dt>
              <dd className="font-display text-lg font-semibold text-[#0B1220]">
                {filteredEvents.length}
              </dd>
            </div>
            <div className="flex items-center justify-between py-2.5">
              <dt className="text-sm text-[#3B4558]">Maneuver study</dt>
              <dd className="font-display text-lg font-semibold text-[#0B1220]">
                {latestManeuverAssessment ? 'Attached' : 'None'}
              </dd>
            </div>
          </dl>

          <div className="space-y-1 border-t border-[#0B1220]/12 pt-4">
            <div className="text-sm font-semibold text-[#0B1220] mb-1">Edition options</div>
            <label className="min-h-12 flex items-center gap-3 text-base text-[#3B4558] cursor-pointer">
              <input
                type="checkbox"
                checked={riskOnlyFilter}
                onChange={(e) => setRiskOnlyFilter(e.target.checked)}
                className="h-5 w-5 accent-[#0B1220]"
              />
              <span>Moderate / High / Critical only</span>
            </label>
            <label className="min-h-12 flex items-center gap-3 text-base text-[#3B4558] cursor-pointer">
              <input
                type="checkbox"
                checked={includeVectors}
                onChange={(e) => setIncludeVectors(e.target.checked)}
                className="h-5 w-5 accent-[#0B1220]"
              />
              <span>Include GCRS / RTN vectors</span>
            </label>
          </div>

          <Button
            variant="primary"
            size="md"
            className="w-full"
            onClick={() => window.print()}
          >
            <Printer className="h-4 w-4" aria-hidden="true" />
            <span>Print dossier</span>
          </Button>
        </aside>

        {/* Print-Pure Solid Black-on-White Paper Document */}
        <div className="lg:col-span-8 print:col-span-12">
          <article className="kessler-paper mx-auto max-w-[980px] rounded-2xl p-6 sm:p-10 space-y-8 shadow-xl print:shadow-none text-black bg-white">
            <motion.header
              initial={prefersReduced ? false : { opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.25, ease: MOTION_EASE }}
              className="border-b-2 border-black pb-5 space-y-3"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-sm font-semibold tracking-tight text-black">
                  Kessler Orbital Surveillance Record
                </span>
                <Badge tone="paperNeutral">Analytical Decision Support — Non-Command</Badge>
              </div>
              <h2 className="font-display text-2xl font-bold tracking-tight text-black">
                Conjunction Screening &amp; Hypothetical Maneuver Dossier
              </h2>
              <dl className="grid grid-cols-2 sm:grid-cols-4 gap-4 pt-2 text-sm tabular-nums text-black">
                <div>
                  <dt className="text-sm text-black">Generated UTC</dt>
                  <dd className="font-semibold text-black">{formatUtcTimestamp(generatedUtc)}</dd>
                </div>
                <div>
                  <dt className="text-sm text-black">Dataset Identity</dt>
                  <dd className="font-semibold text-black">
                    {latestScreening?.summary.dataset_id.slice(0, 12) ??
                      latestManeuverAssessment?.dataset_id.slice(0, 12) ??
                      datasetIdentity?.slice(0, 12) ??
                      'Unavailable'}
                  </dd>
                </div>
                <div>
                  <dt className="text-sm text-black">Catalog Feed</dt>
                  <dd className="font-semibold text-black">
                    {latestScreening?.summary.data_source_status ?? summary?.data_source_status ?? 'unknown'} (
                    {latestScreening?.summary.freshness ?? 'unknown'})
                  </dd>
                </div>
                <div>
                  <dt className="text-sm text-black">Tracked Objects</dt>
                  <dd className="font-semibold text-black">
                    {latestScreening?.summary.available_objects ?? summary?.total_tracked ?? '—'}
                  </dd>
                </div>
              </dl>
            </motion.header>

            {/* Section 1: Conjunction Screening */}
            <motion.section
              initial={prefersReduced ? false : { opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.28, delay: 0.08, ease: MOTION_EASE }}
              className="space-y-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-black pb-2">
                <h3 className="font-display text-lg font-semibold text-black">
                  1. Conjunction Screening &amp; Risk Summary
                </h3>
                {latestScreening ? (
                  <Badge tone="paperNeutral">
                    Completeness: {latestScreening.summary.completeness} (
                    {latestScreening.summary.fully_screened_pairs}/{latestScreening.summary.eligible_pairs} pairs)
                  </Badge>
                ) : null}
              </div>

              {latestScreening ? (
                <>
                  <div className="border-l-2 border-black bg-white p-3.5 text-base text-black flex items-start gap-2.5">
                    <ShieldAlert className="h-4 w-4 shrink-0 text-black mt-1" aria-hidden="true" />
                    <div>
                      <strong>Scientific Constraints:</strong> Predicted close approaches under the {latestScreening.summary.threshold_km} km threshold within {latestScreening.summary.horizon_hours} h use GP/OMM elements propagated via SGP4. Probability of Collision (Pc) is unavailable because public OMM records omit state covariance matrices and hard-body radii; displayed scores (0–100) are heuristic rankings only.
                      {latestScreening.summary.is_truncated ? ' Screening output was truncated at the requested limit.' : ''}
                    </div>
                  </div>

                  {filteredEvents.length === 0 ? (
                    <p className="text-base text-black py-4">
                      No screened close approaches match the active dossier filter.
                    </p>
                  ) : (
                    <div className="overflow-x-auto border border-black">
                      <table className="w-full border-collapse text-left text-sm">
                        <thead className="bg-white text-sm font-semibold text-black border-b border-black">
                          <tr>
                            <th scope="col" className="px-3 py-2.5">Risk Tier &amp; Score</th>
                            <th scope="col" className="px-3 py-2.5">TCA (UTC)</th>
                            <th scope="col" className="px-3 py-2.5">Min Miss (km)</th>
                            <th scope="col" className="px-3 py-2.5">Speed (km/s)</th>
                            <th scope="col" className="px-3 py-2.5">Conjunction Pair</th>
                            <th scope="col" className="px-3 py-2.5">Data Confidence</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-black text-sm tabular-nums text-black">
                          {filteredEvents.map((ev) => {
                            const risk = latestRiskByEventId[ev.event_id];
                            return (
                              <tr key={ev.event_id}>
                                <td className="px-3 py-2.5">
                                  {risk ? (
                                    <Badge
                                      tone={
                                        risk.risk_classification === 'CRITICAL' || risk.risk_classification === 'HIGH'
                                          ? 'paperRed'
                                          : risk.risk_classification === 'MODERATE'
                                            ? 'paperAmber'
                                            : 'paperNeutral'
                                      }
                                    >
                                      {risk.risk_classification} ({risk.risk_score.toFixed(1)})
                                    </Badge>
                                  ) : (
                                    'Unassessed'
                                  )}
                                </td>
                                <td className="px-3 py-2.5">{formatUtcTimestamp(ev.tca_utc)}</td>
                                <td className="px-3 py-2.5 font-semibold">{ev.minimum_separation_km.toFixed(3)}</td>
                                <td className="px-3 py-2.5">{ev.relative_speed_km_s.toFixed(2)}</td>
                                <td className="px-3 py-2.5">
                                  <div className="font-semibold text-black">
                                    {ev.object_a.object_name} vs {ev.object_b.object_name}
                                  </div>
                                  <div className="text-sm text-black">
                                    #{ev.object_a.norad_cat_id} / #{ev.object_b.norad_cat_id}
                                  </div>
                                  {includeVectors ? (
                                    <div className="font-mono text-sm text-black">
                                      Δr [{ev.relative_position_gcrs_km.x_km.toFixed(2)}, {ev.relative_position_gcrs_km.y_km.toFixed(2)}, {ev.relative_position_gcrs_km.z_km.toFixed(2)}] km
                                    </div>
                                  ) : null}
                                </td>
                                <td className="px-3 py-2.5">
                                  {risk ? risk.data_confidence.confidence_level : ev.object_a.freshness}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}
                </>
              ) : (
                <p className="text-base text-black">
                  No Conjunction sweep recorded in this session yet.
                </p>
              )}
            </motion.section>

            {/* Section 2: Hypothetical Maneuver Study */}
            <motion.section
              initial={prefersReduced ? false : { opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.28, delay: 0.16, ease: MOTION_EASE }}
              className="space-y-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-black pb-2">
                <h3 className="font-display text-lg font-semibold text-black">
                  2. Hypothetical Avoidance Maneuver Verification
                </h3>
                <Badge tone="paperRed">unverified_hypothetical (approved: false)</Badge>
              </div>

              {latestManeuverAssessment ? (
                <div className="space-y-4 text-base text-black">
                  <div className="border-l-2 border-black bg-white p-3.5 flex items-start gap-2.5">
                    <AlertTriangle className="h-4 w-4 shrink-0 text-black mt-1" aria-hidden="true" />
                    <div>
                      <strong>Hypothetical Simulation Notice:</strong> Capability status is <code>{latestManeuverAssessment.capability_status}</code> and operational approval is strictly <code>false</code>. Propagation uses central gravity + J2 via DOP853; solar radiation pressure and finite burn losses are excluded.
                    </div>
                  </div>

                  <dl className="grid grid-cols-2 sm:grid-cols-4 gap-4 border border-black bg-white p-4 text-sm tabular-nums">
                    <div>
                      <dt className="text-sm text-black">Assessment Outcome</dt>
                      <dd className="font-semibold text-black break-words">
                        {latestManeuverAssessment.final_status}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-sm text-black">Burn Ignition UTC</dt>
                      <dd className="font-semibold text-black">
                        {formatUtcTimestamp(latestManeuverAssessment.selected_burn_time_utc)}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-sm text-black">Selected ΔV</dt>
                      <dd className="font-semibold text-black">
                        {latestManeuverAssessment.selected_delta_v
                          ? `${latestManeuverAssessment.selected_delta_v.magnitude_m_s.toFixed(3)} m/s`
                          : 'None'}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-sm text-black">Predicted Improvement</dt>
                      <dd className="font-semibold text-black">
                        {latestManeuverAssessment.representation_consistent_improvement_km !== null
                          ? `+${latestManeuverAssessment.representation_consistent_improvement_km.toFixed(3)} km`
                          : '—'}
                      </dd>
                    </div>
                  </dl>

                  {includeVectors && latestManeuverAssessment.selected_delta_v ? (
                    <div className="border border-black bg-white p-3 font-mono text-sm tabular-nums">
                      RTN Impulse Vector: R {latestManeuverAssessment.selected_delta_v.radial_m_s.toFixed(4)} m/s,{' '}
                      T {latestManeuverAssessment.selected_delta_v.along_track_m_s.toFixed(4)} m/s,{' '}
                      N {latestManeuverAssessment.selected_delta_v.cross_track_m_s.toFixed(4)} m/s
                    </div>
                  ) : null}

                  {latestManeuverAssessment.secondary_screening ? (
                    <div className="border border-black bg-white p-4 space-y-1.5 text-base">
                      <div className="font-semibold text-black">
                        Secondary Catalog Screening: {latestManeuverAssessment.secondary_screening.final_status}
                      </div>
                      <p className="text-black">
                        Assessed {latestManeuverAssessment.secondary_screening.coverage.fully_assessed_objects} of{' '}
                        {latestManeuverAssessment.secondary_screening.coverage.eligible_objects} eligible catalog objects ({latestManeuverAssessment.secondary_screening.completeness}). Conflicts: {latestManeuverAssessment.secondary_screening.conflict_count} ({latestManeuverAssessment.secondary_screening.newly_introduced_count} newly introduced, {latestManeuverAssessment.secondary_screening.worsened_existing_count} worsened).
                      </p>
                    </div>
                  ) : (
                    <p className="text-base text-black">
                      Secondary catalog screening not completed for this study; treat unscreened catalog crossings as unverified.
                    </p>
                  )}

                  {latestManeuverSimulation?.maneuver_induced_deviations ? (
                    <p className="text-base tabular-nums text-black">
                      Simulated max trajectory excursion: {latestManeuverSimulation.maneuver_induced_deviations.max_position_diff_km.toFixed(2)} km across {latestManeuverSimulation.actual_completed_duration_seconds} s window.
                    </p>
                  ) : null}
                </div>
              ) : (
                <p className="text-base text-black">
                  No maneuver assessment has been executed in this session.
                </p>
              )}
            </motion.section>
          </article>
        </div>
      </div>
    </div>
  );
}
