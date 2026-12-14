import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { ReactNode } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AnalyticsView } from '@/components/dashboard/AnalyticsView';
import { ConjunctionsView } from '@/components/dashboard/ConjunctionsView';
import { FlightDirectorView } from '@/components/dashboard/FlightDirectorView';
import { ManeuversView } from '@/components/dashboard/ManeuversView';
import { OverviewShowcase } from '@/components/dashboard/OverviewShowcase';
import { LandingView } from '@/components/landing/LandingView';
import { TopNavBar } from '@/components/layout/TopNavBar';
import { formatCategoryLabel } from '@/lib/coordinates';
import { MissionControlProvider, useMissionControl } from '@/state/missionControlContext';
import type {
  CollisionScreenResponse,
  OrbitPredictionResponse,
  OrbitalPosition,
  SatelliteRecord,
  SatelliteSummaryResponse,
} from '@/types/api';

const ISS_RECORD: SatelliteRecord = {
  norad_cat_id: 25544,
  object_name: 'ISS (ZARYA)',
  object_id: '1998-067A',
  category: 'iss',
  epoch: '2026-12-03T10:00:00Z',
  retrieved_at: '2026-12-03T12:00:00Z',
  mean_motion: 15.495,
  eccentricity: 0.00072,
  inclination: 51.6416,
  ra_of_asc_node: 120.5,
  arg_of_pericenter: 45.2,
  mean_anomaly: 180.0,
  bstar: 0.00012,
  skyfield_valid: true,
  source_provider: 'celestrak',
  source_category: 'stations',
  freshness: 'fresh',
  raw_omm: {},
};

const ISS_POS: OrbitalPosition = {
  norad_cat_id: 25544,
  object_name: 'ISS (ZARYA)',
  category: 'iss',
  source_category: 'stations',
  calculation_timestamp_utc: '2026-12-03T12:00:00Z',
  position: { x_km: 4100, y_km: 3200, z_km: 4200 },
  velocity: { vx_km_s: -4.2, vy_km_s: 5.8, vz_km_s: 2.1, speed_km_s: 7.66 },
  geographic: { latitude_deg: 28.4, longitude_deg: -62.1, altitude_km: 418.4 },
  orbital_epoch: '2026-12-03T10:00:00Z',
  retrieved_at: '2026-12-03T12:00:00Z',
  orbital_element_age_seconds: 7200,
  freshness: 'fresh',
};

const SUMMARY: SatelliteSummaryResponse = {
  total_tracked: 594,
  iss_count: 1,
  starlink_count: 10,
  debris_count: 583,
  last_retrieved_at: '2026-12-03T12:00:00Z',
  data_source_status: 'live',
  offline_mode: false,
  warnings: [],
};

const BASE_MS = Date.now();
const ISO_0 = new Date(BASE_MS).toISOString();
const ISO_1 = new Date(BASE_MS + 600_000).toISOString();
const ISO_2 = new Date(BASE_MS + 1_200_000).toISOString();

const SAMPLE_TRAJECTORY = {
  norad_cat_id: 25544,
  object_name: 'ISS (ZARYA)',
  category: 'iss',
  start_time_utc: ISO_0,
  end_time_utc: ISO_2,
  duration_hours: 1,
  step_seconds: 600,
  sample_count: 3,
  failed_sample_count: 0,
  coordinate_frame: 'GCRS',
  geographic_datum: 'WGS84',
  propagation_model: 'SGP4',
  data_source_status: 'live',
  freshness: 'fresh',
  offline_mode: false,
  reference_time_mode: 'realtime',
  warnings: [],
  trajectory: [
    {
      timestamp_utc: ISO_0,
      position: { x_km: 4100, y_km: 3200, z_km: 4200 },
      velocity: { vx_km_s: -4.2, vy_km_s: 5.8, vz_km_s: 2.1, speed_km_s: 7.66 },
      geographic: { latitude_deg: 28.4, longitude_deg: -62.1, altitude_km: 418.4 },
    },
    {
      timestamp_utc: ISO_1,
      position: { x_km: 2200, y_km: 4800, z_km: 4100 },
      velocity: { vx_km_s: -5.1, vy_km_s: 4.9, vz_km_s: -1.8, speed_km_s: 7.67 },
      geographic: { latitude_deg: 41.2, longitude_deg: -31.5, altitude_km: 420.1 },
    },
    {
      timestamp_utc: ISO_2,
      position: { x_km: -900, y_km: 5600, z_km: 3700 },
      velocity: { vx_km_s: -5.8, vy_km_s: 3.1, vz_km_s: -3.9, speed_km_s: 7.65 },
      geographic: { latitude_deg: 50.8, longitude_deg: 11.4, altitude_km: 421.9 },
    },
  ],
} as unknown as OrbitPredictionResponse;

const SCREENING_PAYLOAD: CollisionScreenResponse = {
  summary: {
    screening_id: 'scr-airglow-1',
    dataset_id: 'ds-airglow-1',
    screening_mode: 'single_vs_all',
    start_time_utc: '2026-12-03T12:00:00Z',
    end_time_utc: '2026-12-04T12:00:00Z',
    generated_at_utc: '2026-12-03T12:00:00Z',
    evaluation_reference_time_utc: '2026-12-03T12:00:00Z',
    horizon_hours: 24,
    coarse_step_seconds: 60,
    threshold_km: 25,
    target_norad_id: null,
    category_filter: null,
    result_limit: 50,
    available_objects: 594,
    selected_objects: 594,
    filtered_out_objects: 0,
    eligible_pairs: 6413,
    fully_screened_pairs: 6413,
    partially_screened_pairs: 0,
    unprocessed_pairs: 0,
    skipped_pairs: 0,
    failed_objects: 0,
    failed_propagation_samples: 0,
    candidate_intervals: 1,
    subdivided_intervals: 1,
    unresolved_intervals: 0,
    unexamined_intervals: 0,
    refinement_failures: 0,
    total_events_detected: 1,
    retained_events: 1,
    returned_events: 1,
    is_truncated: false,
    is_count_incomplete: false,
    served_from_cache: false,
    computation_time_ms: 28,
    coordinate_frame: 'GCRS',
    propagation_model: 'SGP4',
    data_source_status: 'live',
    freshness: 'fresh',
    offline_mode: false,
    reference_time_mode: 'realtime',
    completeness: 'complete',
    warnings: [],
  },
  events: [
    {
      event_id: 'ev-airglow-1',
      dataset_id: 'ds-airglow-1',
      tca_utc: '2026-12-03T18:30:00Z',
      minimum_separation_km: 3.456,
      relative_speed_km_s: 14.2,
      relative_position_gcrs_km: { x_km: 1.2, y_km: -2.1, z_km: 2.5 },
      relative_velocity_gcrs_km_s: { vx_km_s: 8.1, vy_km_s: -9.5, vz_km_s: 6.8, speed_km_s: 14.2 },
      time_until_tca_seconds: 23400,
      has_passed: false,
      refinement_status: 'converged',
      achieved_tolerance_seconds: 0.01,
      is_boundary_constrained: false,
      object_a: {
        object_name: 'ISS (ZARYA)',
        norad_cat_id: 25544,
        category: 'iss',
        orbital_epoch_utc: '2026-12-03T10:00:00Z',
        retrieved_at_utc: '2026-12-03T12:00:00Z',
        position_gcrs_km: { x_km: 6780, y_km: 0, z_km: 0 },
        velocity_gcrs_km_s: { vx_km_s: 0, vy_km_s: 7.66, vz_km_s: 0, speed_km_s: 7.66 },
        orbital_element_age_at_tca_seconds: 30600,
        freshness: 'fresh',
        data_source_status: 'live',
      },
      object_b: {
        object_name: 'COSMOS 2251 DEB',
        norad_cat_id: 34567,
        category: 'debris',
        orbital_epoch_utc: '2026-12-03T10:00:00Z',
        retrieved_at_utc: '2026-12-03T12:00:00Z',
        position_gcrs_km: { x_km: 6781.2, y_km: -2.1, z_km: 2.5 },
        velocity_gcrs_km_s: { vx_km_s: -8.1, vy_km_s: -1.84, vz_km_s: -6.8, speed_km_s: 10.7 },
        orbital_element_age_at_tca_seconds: 30600,
        freshness: 'fresh',
        data_source_status: 'live',
      },
      warnings: [],
    },
  ],
};

function renderWithProvider(ui: ReactNode) {
  return render(<MissionControlProvider>{ui}</MissionControlProvider>);
}

describe('Airglow redesign interactive features', () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    window.history.replaceState(null, '', '/');
  });

  it('formats ISS consistently without Iss, renders OrbitShapeDiagram, and scrubs altitude trajectory to playback', () => {
    expect(formatCategoryLabel('iss')).toBe('ISS');
    expect(formatCategoryLabel('starlink')).toBe('Starlink');
    expect(formatCategoryLabel('debris')).toBe('Debris');

    const posMap = new Map<number, OrbitalPosition>([[25544, ISS_POS]]);

    function ObservatoryHarness() {
      const ctx = useMissionControl();
      return (
        <>
          <span data-testid="clock-mode">{ctx.clockMode}</span>
          <button type="button" onClick={() => ctx.selectSatellite(25544)}>
            Inspect ISS target
          </button>
          <OverviewShowcase
            summary={SUMMARY}
            satellites={[ISS_RECORD]}
            positions={[ISS_POS]}
            positionsByNorad={posMap}
            selectedLimitCount={100}
            totalAvailableForPropagation={594}
            successfulPropagationCount={1}
            failedPropagationCount={0}
            warnings={[]}
            searchInputRef={{ current: null }}
            satellitesLoading={false}
            satellitesError={false}
            selectedRecord={ISS_RECORD}
            selectedBatchPos={ISS_POS}
            singlePosition={undefined}
            singlePositionError={null}
            trajectory={SAMPLE_TRAJECTORY}
            secondaryTrajectory={undefined}
            trajectoryLoading={false}
            trajectoryError={null}
            offlineMode={false}
            renderGlobe={false}
          />
        </>
      );
    }

    renderWithProvider(<ObservatoryHarness />);

    fireEvent.click(screen.getByRole('button', { name: 'Inspect ISS target' }));

    expect(screen.queryByText('Iss')).not.toBeInTheDocument();
    expect(screen.getAllByText('ISS').length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('Orbit shape (2-Body)')).toBeInTheDocument();
    expect(screen.getByText('Perigee')).toBeInTheDocument();
    expect(screen.getAllByText('Eccentricity').length).toBeGreaterThanOrEqual(1);

    const slider = screen.getByLabelText('Scrub altitude trajectory on globe');
    fireEvent.change(slider, { target: { value: '2' } });

    expect(screen.getByTestId('clock-mode')).toHaveTextContent('playback');
    expect(slider).toHaveValue('2');

    cleanup();

    renderWithProvider(
      <AnalyticsView
        summary={SUMMARY}
        satellites={[ISS_RECORD]}
        positions={[ISS_POS]}
        positionsByNorad={posMap}
      />,
    );
    expect(screen.queryByText('Iss')).not.toBeInTheDocument();
    expect(screen.getAllByText('ISS').length).toBeGreaterThanOrEqual(2);
  });

  it('scrubs ConjunctionsView TCA approach offset (#encounter-tca-scrubber) and resets cleanly', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((url: string) => {
        if (url === '/api/collisions/jobs') {
          return Promise.resolve(
            new Response(JSON.stringify({ job_id: 'job-airglow-1', status: 'completed', progress: { stage: 'completed', completed_units: 1, total_units: 1, percent: 100, indeterminate: false, updated_at_utc: '2026-12-03T12:00:00Z' }, queue_wait_seconds: 0, elapsed_execution_seconds: 0.1 }), { status: 200 }),
          );
        }
        if (url === '/api/collisions/jobs/job-airglow-1/result' || url.startsWith('/api/collisions/screen')) {
          return Promise.resolve(new Response(JSON.stringify(SCREENING_PAYLOAD), { status: 200 }));
        }
        if (url.startsWith('/api/orbits/')) {
          return Promise.resolve(new Response(JSON.stringify({ detail: 'Optional' }), { status: 404 }));
        }
        return Promise.resolve(
          new Response(
            JSON.stringify({
              summary: { total_assessed: 1 },
              assessments: [
                {
                  event_id: 'ev-airglow-1',
                  dataset_id: 'ds-airglow-1',
                  object_a_norad_id: 25544,
                  object_a_name: 'ISS (ZARYA)',
                  object_a_category: 'iss',
                  object_b_norad_id: 34567,
                  object_b_name: 'COSMOS 2251 DEB',
                  object_b_category: 'debris',
                  tca_utc: '2026-12-03T18:30:00Z',
                  assessment_reference_time_utc: '2026-12-03T12:00:00Z',
                  time_until_tca_seconds: 23400,
                  is_past_conjunction: false,
                  minimum_separation_km: 3.456,
                  relative_speed_km_s: 14.2,
                  risk_score: 78.4,
                  risk_classification: 'HIGH',
                  score_contributions: {
                    separation_score: 85,
                    urgency_score: 64,
                    relative_velocity_score: 72,
                    total_score: 78.4,
                    separation_weight: 0.75,
                    urgency_weight: 0.15,
                    relative_velocity_weight: 0.1,
                  },
                  data_confidence: {
                    confidence_level: 'HIGH',
                    max_orbital_element_age_seconds: 30600,
                    worst_freshness: 'fresh',
                    screening_completeness: 'complete',
                    refinement_status: 'converged',
                    achieved_tolerance_seconds: 0.01,
                    is_boundary_constrained: false,
                    missing_fields: [],
                    uncertainty_factors: [],
                    confidence_note: 'Fresh OMM elements.',
                  },
                  primary_factors: ['Close miss distance'],
                  recommended_priority: 'IMMEDIATE_REVIEW',
                  recommended_action: {
                    action_code: 'SCREEN_MANEUVER',
                    urgency_tier: 'HIGH',
                    requires_data_verification: true,
                    requires_additional_validation: true,
                    summary: 'Evaluate avoidance options using DOP853.',
                  },
                  warnings: [],
                  scientific_limitations: [],
                  algorithm_version: '4.1.0',
                },
              ],
            }),
            { status: 200 },
          ),
        );
      }),
    );

    renderWithProvider(<ConjunctionsView satellites={[ISS_RECORD]} />);

    fireEvent.click(screen.getByRole('button', { name: 'Run screening' }));

    await waitFor(() => {
      expect(screen.getByText('At TCA (0 min)')).toBeInTheDocument();
    });
    expect(screen.getAllByText(/HIGH/i).length).toBeGreaterThanOrEqual(1);

    const scrubber = screen.getByLabelText('Approach time relative to TCA');
    fireEvent.change(scrubber, { target: { value: '-15' } });
    expect(scrubber).toHaveValue('-15');
    expect(screen.getByText('-15 min')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Center at TCA' }));
    expect(scrubber).toHaveValue('0');
    expect(screen.getByText('At TCA (0 min)')).toBeInTheDocument();
  });

  it('transitions smoothly between TopNavBar Intro/logo navigation and LandingView CTA', () => {
    function NavHarness() {
      const ctx = useMissionControl();
      return (
        <>
          <span data-testid="nav-active-tab">{ctx.activeTab}</span>
          <button
            type="button"
            onClick={() => ctx.setLandingTargetProgress(0.65)}
          >
            Simulate scroll
          </button>
          <span data-testid="landing-ref-readout">{ctx.landingProgressRef.current}</span>
          <TopNavBar
            health={{ application: 'Kessler', status: 'operational', version: '0.2.0' }}
            readiness={{
              status: 'ready',
              version: '0.2.0',
              total_tracked: 594,
              data_source_status: 'live',
              offline_mode: false,
              session_store_initialized: true,
            }}
            healthError={false}
            isFetchingHealth={false}
            offlineMode={false}
            dataSourceStatus="live"
            freshness="fresh"
            summary={SUMMARY}
            aiStatus={{
              llm: { enabled: false, provider: 'ollama', model_id: 'disabled' },
              active_sessions: 0,
              estimated_session_memory_bytes: 0,
              session_store_initialized: true,
            }}
            knowledgeStatus={undefined}
          />
          {ctx.activeTab === 'landing' ? (
            <LandingView summary={SUMMARY} satellites={[ISS_RECORD]} positions={[ISS_POS]} offlineMode={false} />
          ) : null}
        </>
      );
    }

    renderWithProvider(<NavHarness />);

    expect(screen.getByTestId('nav-active-tab')).toHaveTextContent('earth-orbit');

    fireEvent.click(screen.getByRole('button', { name: 'Intro' }));
    expect(screen.getByTestId('nav-active-tab')).toHaveTextContent('landing');
    expect(screen.getByText('10 February 2009.')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Simulate scroll' }));
    fireEvent.click(screen.getByRole('button', { name: 'Enter orbital picture' }));
    expect(screen.getByTestId('nav-active-tab')).toHaveTextContent('earth-orbit');
    expect(screen.getByTestId('landing-ref-readout')).toHaveTextContent('0.65');

    fireEvent.click(screen.getByRole('button', { name: 'Kessler orbital story and animation' }));
    expect(screen.getByTestId('nav-active-tab')).toHaveTextContent('landing');
    expect(screen.getByTestId('landing-ref-readout')).toHaveTextContent('0');
  });

  it('shows a real waiting progress status indicator while Kessler Intelligence awaits a backend response', async () => {
    let resolveChat!: (res: Response) => void;
    const pendingChatPromise = new Promise<Response>((resolve) => {
      resolveChat = resolve;
    });

    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === '/api/ai/sessions' && init?.method === 'POST') {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                session_id: 'sess-wait-1',
                context_version: 1,
                created_at_utc: '2026-12-03T12:00:00Z',
                expires_at_utc: '2026-12-03T14:00:00Z',
                security_note: 'local',
              }),
              { status: 201 },
            ),
          );
        }
        if (url === '/api/ai/chat') {
          return pendingChatPromise;
        }
        return Promise.resolve(new Response(JSON.stringify({ detail: 'Optional' }), { status: 404 }));
      }),
    );

    renderWithProvider(
      <FlightDirectorView
        readiness={{
          status: 'ready',
          version: '0.2.0',
          total_tracked: 594,
          data_source_status: 'live',
          offline_mode: false,
          session_store_initialized: true,
        }}
        aiStatus={{
          llm: { enabled: true, provider: 'ollama', model_id: 'qwen2.5:7b-instruct' },
          active_sessions: 1,
          estimated_session_memory_bytes: 256,
          session_store_initialized: true,
        }}
        knowledgeStatus={{
          state: 'ready',
          corpus_version: 'v1',
          processing_id: 'p1',
          index_id: 'i1',
          eligible_chunks_count: 142,
          embedding_model_provisioned: false,
          reranker_model_provisioned: false,
          models_loaded: false,
          warnings: [],
        }}
        selectedRecord={ISS_RECORD}
        selectedPosition={ISS_POS}
      />,
    );

    fireEvent.click(
      screen.getByRole('button', {
        name: /Summarize the current orbital state and data freshness/i,
      }),
    );

    await waitFor(() => {
      expect(screen.getByRole('status')).toHaveTextContent(
        'Resolving server physics facts, NASA handbook citations, and grounded commentary...',
      );
    });

    resolveChat(
      new Response(
        JSON.stringify({
          schema_version: '1.0',
          request_id: 'req-wait-1',
          session_id: 'sess-wait-1',
          context_version: 1,
          generated_at_utc: '2026-12-03T12:00:00Z',
          resolved_intent: 'satellite_status',
          outcome_status: 'succeeded',
          direct_answer: 'ISS (ZARYA) altitude verified at 418.4 km.',
          authoritative_facts: [
            {
              fact_id: 'F1',
              category: 'telemetry',
              label: 'Altitude',
              value: '418.4',
              unit: 'km',
              numeric_value: 418.4,
              timestamp_utc: '2026-12-03T12:00:00Z',
              norad_id: 25544,
              source_service: 'orbit_service',
            },
          ],
          ai_interpretation: null,
          risk_summary: null,
          modeled_constraint_outcome: null,
          resolved_citations: [],
          suggested_next_steps: [],
          missing_information: [],
          uncertainty_and_limitations: [],
          physics_completeness: 'complete',
          evidence_sufficiency: 'sufficient',
          validation_status: 'passed',
          is_abstention: false,
          warnings: [],
          error: null,
        }),
        { status: 200 },
      ),
    );

    await waitFor(() => {
      expect(screen.getByText('ISS (ZARYA) altitude verified at 418.4 km.')).toBeInTheDocument();
    });
  });

  it('disables burn tools with recovery controls on debris-only encounters and unlocks when switched to a spacecraft pair', async () => {
    const debrisOnlyEvent = {
      ...SCREENING_PAYLOAD.events[0]!,
      event_id: 'ev-deb-only',
      object_a: {
        ...SCREENING_PAYLOAD.events[0]!.object_a,
        object_name: 'COSMOS 2251 DEB',
        norad_cat_id: 33839,
        category: 'debris' as const,
      },
      object_b: {
        ...SCREENING_PAYLOAD.events[0]!.object_b,
        object_name: 'COSMOS 2251 DEB',
        norad_cat_id: 34953,
        category: 'debris' as const,
      },
    };
    const spacecraftEvent = {
      ...SCREENING_PAYLOAD.events[0]!,
      event_id: 'ev-iss-deb',
      minimum_separation_km: 12.5,
    };
    const mixedScreening: CollisionScreenResponse = {
      ...SCREENING_PAYLOAD,
      summary: { ...SCREENING_PAYLOAD.summary, returned_events: 2, retained_events: 2, total_events_detected: 2 },
      events: [debrisOnlyEvent, spacecraftEvent],
    };

    function ManeuverDebrisHarness() {
      const ctx = useMissionControl();
      return (
        <>
          <button
            type="button"
            onClick={() => {
              ctx.setLatestScreening(mixedScreening);
              ctx.setConjunctionContext({
                eventId: debrisOnlyEvent.event_id,
                primaryNoradId: debrisOnlyEvent.object_b.norad_cat_id,
                secondaryNoradId: debrisOnlyEvent.object_a.norad_cat_id,
                tcaUtc: debrisOnlyEvent.tca_utc,
                datasetId: debrisOnlyEvent.dataset_id,
              });
            }}
          >
            Seed debris pair
          </button>
          <ManeuversView />
        </>
      );
    }

    renderWithProvider(<ManeuverDebrisHarness />);
    fireEvent.click(screen.getByRole('button', { name: 'Seed debris pair' }));

    await waitFor(() => {
      expect(screen.getByText('Debris-on-debris pair — burns unavailable')).toBeInTheDocument();
    });

    expect(screen.getByRole('button', { name: 'Run assessment' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Optimize Maneuver' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Simulate trajectory in 3D' })).toBeDisabled();

    fireEvent.click(screen.getByRole('button', { name: 'Switch to maneuverable pair' }));

    await waitFor(() => {
      expect(screen.queryByText('Debris-on-debris pair — burns unavailable')).not.toBeInTheDocument();
    });
    expect(screen.getByRole('button', { name: 'Run assessment' })).not.toBeDisabled();
    expect(screen.getByRole('button', { name: 'Optimize Maneuver' })).not.toBeDisabled();
    expect(screen.getByRole('button', { name: 'Simulate trajectory in 3D' })).not.toBeDisabled();
  });

  it('separates View settings popover in OverviewShowcase from time-only ClockControlsBar and offers 404 ISS recovery', () => {
    const posMap = new Map<number, OrbitalPosition>([[25544, ISS_POS]]);

    function ViewAndRecoveryHarness() {
      const ctx = useMissionControl();
      return (
        <>
          <span data-testid="selected-norad">{ctx.selectedNoradId ?? 'none'}</span>
          <button type="button" onClick={() => ctx.selectSatellite(999999)}>
            Select missing NORAD
          </button>
          <OverviewShowcase
            summary={SUMMARY}
            satellites={[ISS_RECORD]}
            positions={[ISS_POS]}
            positionsByNorad={posMap}
            selectedLimitCount={100}
            totalAvailableForPropagation={594}
            successfulPropagationCount={1}
            failedPropagationCount={0}
            warnings={[]}
            searchInputRef={{ current: null }}
            satellitesLoading={false}
            satellitesError={false}
            selectedRecord={undefined}
            selectedBatchPos={undefined}
            singlePosition={undefined}
            singlePositionError="Satellite 999999 not found"
            trajectory={undefined}
            secondaryTrajectory={undefined}
            trajectoryLoading={false}
            trajectoryError={null}
            offlineMode={false}
            renderGlobe={false}
          />
        </>
      );
    }

    renderWithProvider(<ViewAndRecoveryHarness />);

    // View popover starts closed; clock controls stay hidden when nothing is selected
    expect(screen.queryByRole('button', { name: 'Real-time' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Fixed demo' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Playback' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Unselect object' })).not.toBeInTheDocument();

    expect(screen.queryByRole('dialog', { name: 'Earth view settings' })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'View' }));
    const viewDialog = screen.getByRole('dialog', { name: 'Earth view settings' });
    expect(viewDialog).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Sunlight' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Terminator' })).toBeInTheDocument();
    expect(screen.getByLabelText('Map imagery layer')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Reset globe view' })).toBeInTheDocument();

    // Missing NORAD recovery flow + ClockControlsBar + explicit Unselect
    fireEvent.click(screen.getByRole('button', { name: 'Select missing NORAD' }));
    expect(screen.getByText(/NORAD #999999 is not present in the current catalog/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Real-time' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Fixed demo' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Playback' })).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Select ISS (#25544)' }));
    expect(screen.getByTestId('selected-norad')).toHaveTextContent('25544');

    // Catalog row re-click unselects so nothing is selected and clock bar hides
    fireEvent.click(screen.getByRole('button', { name: /Objects/i }));
    fireEvent.click(screen.getByRole('button', { name: /ISS \(ZARYA\)/i }));
    expect(screen.getByTestId('selected-norad')).toHaveTextContent('none');
    expect(screen.queryByRole('button', { name: 'Real-time' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Unselect object' })).not.toBeInTheDocument();

    // Re-selecting ISS shows Unselect buttons; clicking Unselect clears everything
    fireEvent.click(screen.getByRole('button', { name: /ISS \(ZARYA\)/i }));
    expect(screen.getByTestId('selected-norad')).toHaveTextContent('25544');
    expect(screen.getAllByRole('button', { name: 'Unselect object' }).length).toBeGreaterThanOrEqual(1);
    fireEvent.click(screen.getAllByRole('button', { name: 'Unselect object' })[0]!);
    expect(screen.getByTestId('selected-norad')).toHaveTextContent('none');
    expect(screen.queryByRole('button', { name: 'Real-time' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Fixed demo' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Playback' })).not.toBeInTheDocument();
  });

  it('renders NASA SVS 5258 muted opening video stage before LandingView scroll sections', () => {
    renderWithProvider(
      <LandingView
        summary={SUMMARY}
        satellites={[ISS_RECORD]}
        positions={[ISS_POS]}
        offlineMode={false}
        renderGlobe={false}
      />,
    );

    const videoStage = document.getElementById('landing-video-stage');
    expect(videoStage).toBeInTheDocument();
    const videoEl = videoStage?.querySelector('video');
    expect(videoEl).toBeInTheDocument();
    expect(videoEl).toHaveAttribute('loop');
    const videoSource = videoStage?.querySelector('video source');
    expect(videoSource).toHaveAttribute('src', '/media/all_trackable_1080p60.mp4');
    expect(screen.queryByText(/NASA's Scientific Visualization Studio/i)).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Pause video' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Play video' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Skip video' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Skip to app' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Still view/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
    expect(videoStage?.querySelectorAll('button')).toHaveLength(0);

    expect(
      screen.getAllByText('Thousands of objects circle the Earth at more than 7 kilometres a second.').length,
    ).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('Some are satellites. Many are debris.')).toBeInTheDocument();

    expect(screen.getByText(/Preliminary screening from public data\. Not certified for operations\./i)).toBeInTheDocument();
  });

  it('allows clearing and typing freely in numeric inputs without mid-edit snap-back', () => {
    renderWithProvider(<ConjunctionsView satellites={[ISS_RECORD]} />);
    fireEvent.click(screen.getByRole('button', { name: 'Parameters' }));
    const horizonInput = screen.getByLabelText('Horizon (hours)') as HTMLInputElement;
    fireEvent.change(horizonInput, { target: { value: '' } });
    expect(horizonInput.value).toBe('');
    fireEvent.change(horizonInput, { target: { value: '48' } });
    expect(horizonInput.value).toBe('48');

    cleanup();

    function ManeuverEditHarness() {
      const ctx = useMissionControl();
      return (
        <>
          <button type="button" onClick={() => ctx.setLatestScreening(SCREENING_PAYLOAD)}>
            Seed screening
          </button>
          <ManeuversView />
        </>
      );
    }

    renderWithProvider(<ManeuverEditHarness />);
    fireEvent.click(screen.getByRole('button', { name: 'Seed screening' }));
    const minDvInput = screen.getByLabelText('Min ΔV (m/s)') as HTMLInputElement;
    fireEvent.change(minDvInput, { target: { value: '' } });
    expect(minDvInput.value).toBe('');
    fireEvent.change(minDvInput, { target: { value: '0.25' } });
    expect(minDvInput.value).toBe('0.25');
  });
});
