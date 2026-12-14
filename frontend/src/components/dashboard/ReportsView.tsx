import { useMemo, useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { AlertTriangle, Download, FileText, Printer, ShieldAlert } from 'lucide-react';
import { downloadSimulationReportPdf } from '@/api/endpoints';
import { SafeMarkdown } from '@/components/common/SafeMarkdown';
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
    latestManeuverAssessment: assessment,
    latestManeuverSimulation: simulation,
    conjunctionContext,
    latestSimulationScenario,
    latestSimulationAvoidance,
    latestSimulationAiResponse,
    setActiveTab,
    datasetIdentity,
  } = useMissionControl();

  const latestManeuverAssessment = assessment &&
    (!latestScreening || (latestScreening.summary.dataset_id === assessment.dataset_id &&
      latestScreening.events.some(e => e.event_id === assessment.conjunction_event_id))) &&
    (!conjunctionContext.eventId || (conjunctionContext.eventId === assessment.conjunction_event_id &&
      conjunctionContext.datasetId === assessment.dataset_id)) ? assessment : null;
  const burn = latestManeuverAssessment?.selected_delta_v;
  const latestManeuverSimulation = simulation && burn && latestManeuverAssessment &&
    simulation.integration_status === 'completed' &&
    simulation.target_norad_id === latestManeuverAssessment.search_evidence?.requested.target_norad_id &&
    simulation.dynamics?.dynamics_model === latestManeuverAssessment.search_evidence?.dynamics &&
    simulation.dataset_id === latestManeuverAssessment.dataset_id &&
    simulation.conjunction_event_id === latestManeuverAssessment.conjunction_event_id &&
    simulation.maneuver_time_utc === latestManeuverAssessment.selected_burn_time_utc &&
    simulation.delta_v.radial_m_s === burn.radial_m_s &&
    simulation.delta_v.along_track_m_s === burn.along_track_m_s &&
    simulation.delta_v.cross_track_m_s === burn.cross_track_m_s ? simulation : null;

  const prefersReduced = useReducedMotion();
  const [riskOnlyFilter, setRiskOnlyFilter] = useState(false);
  const [includeVectors, setIncludeVectors] = useState(true);
  const [pdfExporting, setPdfExporting] = useState(false);
  const [pdfError, setPdfError] = useState<string | null>(null);

  const generatedUtc = useMemo(() => new Date().toISOString(), []);

  const filteredEvents = useMemo(() => {
    const evs = latestScreening?.events ?? [];
    if (!riskOnlyFilter) return evs;
    return evs.filter((ev) => {
      const level = latestRiskByEventId[ev.event_id]?.risk_classification;
      return level === 'CRITICAL' || level === 'HIGH' || level === 'MODERATE';
    });
  }, [latestScreening, latestRiskByEventId, riskOnlyFilter]);

  const hasAnyVerifiedData = Boolean(
    latestScreening || latestManeuverAssessment || latestSimulationScenario,
  );

  const matchingAiResponse =
    latestSimulationScenario &&
    latestSimulationAiResponse?.simulation_evidence?.scenario_id === latestSimulationScenario.scenario_id
      ? latestSimulationAiResponse
      : null;

  const handleDownloadSimulationPdf = async () => {
    if (!latestSimulationScenario || pdfExporting) return;
    setPdfExporting(true);
    setPdfError(null);
    try {
      const evSnap = matchingAiResponse?.simulation_evidence;
      const aiVer = evSnap ? `${evSnap.scenario_version}:${evSnap.avoidance_version}` : null;
      const validAiText =
        matchingAiResponse?.outcome_status === 'succeeded_grounded' && matchingAiResponse.ai_interpretation
          ? matchingAiResponse.ai_interpretation.explanation.slice(0, 1800)
          : null;
      const { blob, filename } = await downloadSimulationReportPdf(
        latestSimulationScenario.scenario_id,
        validAiText,
        validAiText ? aiVer : null,
      );
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setPdfError(err instanceof Error ? err.message : 'PDF export failed.');
    } finally {
      setPdfExporting(false);
    }
  };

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
            <Button variant="primary" size="md" onClick={() => setActiveTab('simulation-lab')}>
              Open Simulation Lab
            </Button>
            <Button variant="default" size="md" onClick={() => setActiveTab('conjunctions')}>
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
            <div className="flex items-center justify-between py-2.5">
              <dt className="text-sm text-[#3B4558]">Simulation dossier</dt>
              <dd className="font-display text-lg font-semibold text-[#0B1220]">
                {latestSimulationScenario ? latestSimulationScenario.scenario_id : 'None'}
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

          <div className="space-y-2.5">
            {latestSimulationScenario ? (
              <Button
                variant="ink"
                size="md"
                className="w-full"
                disabled={pdfExporting}
                onClick={() => void handleDownloadSimulationPdf()}
              >
                <Download className="h-4 w-4" aria-hidden="true" />
                <span>{pdfExporting ? 'Exporting PDF...' : 'Download Simulation PDF'}</span>
              </Button>
            ) : null}
            <Button
              variant="primary"
              size="md"
              className="w-full"
              onClick={() => window.print()}
            >
              <Printer className="h-4 w-4" aria-hidden="true" />
              <span>Print dossier</span>
            </Button>
            {pdfError ? (
              <div className="rounded-lg border border-[#C81E4B]/30 bg-[#FEF2F2] p-2.5 text-xs text-[#991B1B]">
                {pdfError}
              </div>
            ) : null}
          </div>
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
                      {latestScreening.summary.is_truncated ? ` This report covers the loaded page of ${latestScreening.summary.returned_events} out of ${latestScreening.summary.total_events_detected} detected encounters.` : ''}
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
                      <strong>Maneuver dataset</strong> <code>{latestManeuverAssessment.dataset_id}</code>. <strong>Hypothetical Simulation Notice:</strong> Capability status is <code>{latestManeuverAssessment.capability_status}</code> and operational approval is strictly <code>false</code>. Propagation uses {latestManeuverAssessment.search_evidence?.dynamics === 'central_gravity' ? 'central gravity' : 'central gravity + J2'} via DOP853. Solar radiation pressure and finite burn losses are excluded.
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
                  ) : latestManeuverAssessment.evaluated_finalist_outcomes.length ? (
                    latestManeuverAssessment.evaluated_finalist_outcomes.map(f => (
                      <p key={f.candidate_id}>Finalist {f.candidate_id} · {f.final_status} · {f.coverage.fully_assessed_objects}/{f.coverage.eligible_objects} objects ({f.completeness}) · {f.conflict_count} detected conflicts</p>
                    ))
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

            {latestSimulationScenario ? (
              <motion.section
                initial={prefersReduced ? false : { opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.25, ease: MOTION_EASE }}
                className="border-t-2 border-black pt-6 space-y-4"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="font-display text-xl font-semibold text-black">
                    Simulation Laboratory Dossier ({latestSimulationScenario.scenario_id})
                  </h2>
                  <span className="border border-black px-2 py-0.5 text-xs font-semibold uppercase">
                    {latestSimulationScenario.mode === 'hypothetical_collision'
                      ? 'Mode B: Hypothetical Impact'
                      : 'Mode A: Genuine Close Approach'}
                  </span>
                </div>

                <dl className="grid grid-cols-2 sm:grid-cols-4 gap-4 border border-black p-4 text-sm">
                  <div>
                    <dt className="text-black/70">Objects</dt>
                    <dd className="font-semibold text-black">
                      {latestSimulationScenario.primary_object.object_name} vs{' '}
                      {latestSimulationScenario.secondary_object.object_name}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-black/70">Original Miss</dt>
                    <dd className="font-semibold tabular-nums text-black">
                      {latestSimulationScenario.source.original_miss_distance_km.toFixed(6)} km
                    </dd>
                  </div>
                  <div>
                    <dt className="text-black/70">Relative Speed (GCRS)</dt>
                    <dd className="font-semibold tabular-nums text-black">
                      {latestSimulationScenario.source.original_relative_velocity_km_s.toFixed(4)} km/s
                    </dd>
                  </div>
                  <div>
                    <dt className="text-black/70">Risk / Confidence</dt>
                    <dd className="font-semibold text-black">
                      {latestSimulationScenario.source.original_risk_classification ?? 'Unclassified'} (
                      {latestSimulationScenario.source.scientific_confidence ?? 'N/A'})
                    </dd>
                  </div>
                </dl>

                {latestSimulationScenario.mode === 'hypothetical_collision' &&
                latestSimulationScenario.hypothetical_assumption ? (
                  <div className="border border-black bg-amber-50/40 p-4 text-sm space-y-1">
                    <div className="font-semibold text-black">
                      Counterfactual Hypothetical Collision Assumption
                    </div>
                    <p className="text-black">
                      Simulated miss distance: 0.000 km at TCA via raised-cosine displacement (
                      {latestSimulationScenario.hypothetical_assumption.applied_displacement_magnitude_km.toFixed(4)} km).
                      Representative debris (seed {latestSimulationScenario.step9_impact.deterministic_seed}) is
                      illustrative only and not a calibrated breakup forecast.
                    </p>
                  </div>
                ) : null}

                {latestSimulationAvoidance ? (
                  <div className="border border-black p-4 space-y-3 text-sm">
                    <div className="font-semibold text-black">
                      Before-and-After Avoidance Comparison ({latestSimulationAvoidance.target_object_name})
                    </div>
                    <div className="grid grid-cols-3 gap-3 tabular-nums">
                      <div>
                        Original Miss: {latestSimulationAvoidance.original_miss_distance_km.toFixed(6)} km
                      </div>
                      <div>
                        Adjusted Miss: {latestSimulationAvoidance.adjusted_miss_distance_km.toFixed(6)} km
                      </div>
                      <div>
                        Change: {latestSimulationAvoidance.miss_distance_change_km >= 0 ? '+' : ''}
                        {latestSimulationAvoidance.miss_distance_change_km.toFixed(6)} km
                      </div>
                    </div>
                    {(() => {
                      const maxVal = Math.max(
                        latestSimulationAvoidance.original_miss_distance_km,
                        latestSimulationAvoidance.adjusted_miss_distance_km,
                        0.001,
                      );
                      const origW = (latestSimulationAvoidance.original_miss_distance_km / maxVal) * 260;
                      const adjW = (latestSimulationAvoidance.adjusted_miss_distance_km / maxVal) * 260;
                      return (
                        <svg viewBox="0 0 360 64" className="h-16 w-full max-w-md" role="img" aria-label="Before and after separation comparison chart">
                          <text x="0" y="18" fontSize="10" fill="#000">Original</text>
                          <rect x="65" y="8" width={origW} height="14" fill="#64748B" />
                          <text x="0" y="46" fontSize="10" fill="#000">Adjusted</text>
                          <rect x="65" y="36" width={adjW} height="14" fill="#059669" />
                        </svg>
                      );
                    })()}
                    <div className="text-xs text-black/80">
                      Secondary screening: {latestSimulationAvoidance.secondary_screening_status}.{' '}
                      {latestSimulationAvoidance.secondary_screening_note}
                    </div>
                  </div>
                ) : null}

                {matchingAiResponse ? (
                  <div className="border border-black p-4 space-y-3 text-sm">
                    <div className="font-semibold text-black">
                      Kessler Intelligence Assessment ({matchingAiResponse.outcome_status})
                    </div>
                    <SafeMarkdown content={matchingAiResponse.direct_answer} className="text-sm text-black" />
                    {matchingAiResponse.outcome_status === 'succeeded_grounded' &&
                    matchingAiResponse.ai_interpretation ? (
                      <div className="border-t border-black/20 pt-2.5 space-y-1">
                        <div className="text-xs font-semibold uppercase tracking-wide text-[#2F4BC0]">
                          Validated AI Commentary (included in PDF export)
                        </div>
                        <SafeMarkdown
                          content={matchingAiResponse.ai_interpretation.explanation}
                          className="text-sm text-black/90"
                        />
                      </div>
                    ) : (
                      <div className="text-xs text-black/70">
                        Deterministic physics dossier only (no LLM commentary included in PDF export).
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="border border-black/40 p-3 text-xs text-black/80">
                    Deterministic numerical dossier exported without LLM narrative.
                  </div>
                )}
              </motion.section>
            ) : null}
          </article>
        </div>
      </div>
    </div>
  );
}
