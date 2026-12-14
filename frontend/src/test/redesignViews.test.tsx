import { retrieveKnowledgeEvidence } from '@/api/endpoints';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MotionConfig } from 'framer-motion';
import type { ReactNode } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { Footer } from '@/components/layout/Footer';
import { TopNavBar } from '@/components/layout/TopNavBar';
import { CommandPalette } from '@/components/layout/CommandPalette';
import { AnalyticsView } from '@/components/dashboard/AnalyticsView';
import { ClockControlsBar } from '@/components/dashboard/ClockControlsBar';
import { ConjunctionsView } from '@/components/dashboard/ConjunctionsView';
import { FlightDirectorView } from '@/components/dashboard/FlightDirectorView';
import { ManeuversView } from '@/components/dashboard/ManeuversView';
import { OverviewShowcase } from '@/components/dashboard/OverviewShowcase';
import { ReportsView } from '@/components/dashboard/ReportsView';
import { LandingView } from '@/components/landing/LandingView';
import { MissionControlProvider, useMissionControl } from '@/state/missionControlContext';
import type {
  CollisionScreenResponse,
  DecisionSupportResponse,
  FinalManeuverAssessmentResponse,
  KnowledgeRetrievalResponse,
  ManeuverSimulationResult,
  OrbitalPosition,
  SatelliteRecord,
  SatelliteSummaryResponse,
} from '@/types/api';

const SAMPLE_SUMMARY: SatelliteSummaryResponse = {
  total_tracked: 600,
  iss_count: 1,
  starlink_count: 350,
  debris_count: 249,
  last_retrieved_at: '2026-12-03T12:00:00Z',
  data_source_status: 'live',
  offline_mode: false,
  warnings: [],
};

const SAMPLE_RECORD: SatelliteRecord = {
  object_name: 'ISS (ZARYA)',
  norad_cat_id: 25544,
  object_id: '1998-067A',
  category: 'iss',
  epoch: '2026-12-03T10:00:00Z',
  inclination: 51.64,
  eccentricity: 0.0005,
  ra_of_asc_node: 120.1,
  arg_of_pericenter: 45.2,
  mean_anomaly: 180.0,
  mean_motion: 15.5,
  bstar: 0.0001,
  retrieved_at: '2026-12-03T12:00:00Z',
  source_provider: 'celestrak',
  source_category: 'stations',
  freshness: 'fresh',
  skyfield_valid: true,
  raw_omm: {},
};

const SAMPLE_POS: OrbitalPosition = {
  object_name: 'ISS (ZARYA)',
  norad_cat_id: 25544,
  category: 'iss',
  source_category: 'stations',
  calculation_timestamp_utc: '2026-12-03T12:00:00Z',
  orbital_epoch: '2026-12-03T10:00:00Z',
  retrieved_at: '2026-12-03T12:00:00Z',
  orbital_element_age_seconds: 7200,
  freshness: 'fresh',
  position: { x_km: 6780, y_km: 0, z_km: 0 },
  velocity: { vx_km_s: 0, vy_km_s: 7.66, vz_km_s: 0, speed_km_s: 7.66 },
  geographic: { latitude_deg: 21.5, longitude_deg: -40.2, altitude_km: 418.4 },
};

const SAMPLE_SCREENING: CollisionScreenResponse = {
  summary: {
    screening_id: 'scr-1',
    dataset_id: 'ds-12345678',
    screening_mode: 'satellites_vs_debris',
    start_time_utc: '2026-12-03T12:00:00Z',
    end_time_utc: '2026-12-04T12:00:00Z',
    generated_at_utc: '2026-12-03T12:00:01Z',
    evaluation_reference_time_utc: '2026-12-03T12:00:00Z',
    horizon_hours: 24,
    coarse_step_seconds: 60,
    threshold_km: 25,
    target_norad_id: null,
    category_filter: null,
    result_limit: 100,
    available_objects: 600,
    selected_objects: 600,
    filtered_out_objects: 0,
    eligible_pairs: 120,
    fully_screened_pairs: 120,
    partially_screened_pairs: 0,
    unprocessed_pairs: 0,
    skipped_pairs: 0,
    failed_objects: 0,
    failed_propagation_samples: 0,
    candidate_intervals: 3,
    subdivided_intervals: 3,
    unresolved_intervals: 0,
    unexamined_intervals: 0,
    refinement_failures: 0,
    total_events_detected: 1,
    retained_events: 1,
    returned_events: 1,
    is_truncated: false,
    is_count_incomplete: false,
    served_from_cache: false,
    computation_time_ms: 42.5,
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
      event_id: 'ev-abc12345',
      dataset_id: 'ds-12345678',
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

describe('Kessler product-wide redesign verification', () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    window.history.replaceState(null, '', '/');
  });

  it('renders 6-page TopNavBar, readiness popover, and Footer destinations', () => {
    renderWithProvider(
      <>
        <TopNavBar
          health={{ application: 'Kessler', status: 'operational', version: '0.2.0' }}
          readiness={{
            status: 'ready',
            version: '0.2.0',
            total_tracked: 600,
            data_source_status: 'live',
            offline_mode: false,
            session_store_initialized: true,
          }}
          healthError={false}
          isFetchingHealth={false}
          offlineMode={false}
          dataSourceStatus="live"
          freshness="fresh"
          summary={SAMPLE_SUMMARY}
          aiStatus={{
            llm: { enabled: true, provider: 'ollama', model_id: 'qwen2.5:7b-instruct' },
            active_sessions: 1,
            estimated_session_memory_bytes: 512,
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
        />
        <Footer version="0.2.0" />
      </>,
    );

    expect(screen.getByText('Orbital surveillance')).toBeInTheDocument();
    expect(screen.getByText('Orbital Picture')).toBeInTheDocument();
    expect(screen.getByText('Conjunctions')).toBeInTheDocument();
    expect(screen.getByText('Maneuvers')).toBeInTheDocument();
    expect(screen.getByText('Kessler Intelligence')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /More/i })).toBeInTheDocument();
    expect(screen.getByText('Kessler 0.2.0')).toBeInTheDocument();
    expect(
      screen.getByText('Data: CelesTrak. Orbits: SGP4. For analysis only, not approved for spacecraft commands.'),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/NASA's Scientific Visualization Studio/i),
    ).toBeInTheDocument();
    expect(screen.queryByRole('navigation', { name: 'Footer' })).not.toBeInTheDocument();
    expect(screen.queryByText('Handbooks: 142 excerpts')).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /More/i }));
    const moreDialog = screen.getByRole('dialog', { name: 'More pages and system status' });
    expect(moreDialog).toBeInTheDocument();
    expect(screen.getByText('Analytics')).toBeInTheDocument();
    expect(screen.getByText('Reports')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Sources' })).toHaveAttribute('href', 'https://celestrak.org/');
    expect(screen.getByRole('link', { name: 'API docs' })).toHaveAttribute('href', expect.stringMatching(/\/docs$/));
    expect(screen.getByRole('button', { name: 'Intro' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Kessler orbital story and animation' })).toBeInTheDocument();
    const stillToggle = screen.getByRole('button', { name: /Landing: still version/i });
    expect(stillToggle).toBeInTheDocument();
    expect(stillToggle).toHaveAttribute('aria-pressed', 'false');
    fireEvent.click(stillToggle);
    expect(stillToggle).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByText('qwen2.5:7b-instruct')).toBeInTheDocument();
  });

  it('opens Keyboard shortcuts dialog from mobile drawer with pointer-events enabled and closes via Close button', () => {
    renderWithProvider(
      <TopNavBar
        health={{ application: 'Kessler', status: 'operational', version: '0.2.0' }}
        readiness={{
          status: 'ready',
          version: '0.2.0',
          total_tracked: 600,
          data_source_status: 'live',
          offline_mode: false,
          session_store_initialized: true,
        }}
        healthError={false}
        isFetchingHealth={false}
        offlineMode={false}
        dataSourceStatus="live"
        freshness="fresh"
        summary={SAMPLE_SUMMARY}
      />,
    );

    fireEvent.click(screen.getByRole('button', { name: 'Open navigation menu' }));
    fireEvent.click(screen.getByRole('button', { name: 'Keyboard shortcuts' }));

    const dialog = document.querySelector('dialog[aria-labelledby="shortcuts-dialog-title"]');
    expect(dialog).toBeInTheDocument();
    expect(dialog).toHaveAttribute('open');
    expect(dialog).toHaveClass('pointer-events-auto');
    expect(dialog?.closest('header')).toBeNull();

    const closeBtn = screen.getByRole('button', { name: 'Close' });
    fireEvent.click(closeBtn);
    expect(dialog).not.toHaveAttribute('open');
  });

  it('executes conjunction screening, populates encounter inspector, and respects Pc disclosure', async () => {
    const fetchMock = vi.fn().mockImplementation((url: string) => {
      if (url === '/api/collisions/jobs') {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              job_id: 'job-redesign-1',
              status: 'completed',
              deduplicated: false,
              queue_position: null,
              progress: { stage: 'completed', completed_units: 1, total_units: 1, percent: 100, indeterminate: false, updated_at_utc: '2026-12-03T12:00:00Z' },
              elapsed_execution_seconds: 0.1,
              queue_wait_seconds: 0,
              created_at_utc: '2026-12-03T12:00:00Z',
              started_at_utc: '2026-12-03T12:00:00Z',
              updated_at_utc: '2026-12-03T12:00:00Z',
              completed_at_utc: '2026-12-03T12:00:00Z',
              expires_at_utc: null,
              dataset_id: 'ds-12345678',
              resolved_reference_time_utc: '2026-12-03T12:00:00Z',
              summary: SAMPLE_SCREENING.summary,
              diagnostics: null,
              error: null,
            }),
            { status: 200, headers: { 'Content-Type': 'application/json' } },
          ),
        );
      }
      if (url === '/api/collisions/jobs/job-redesign-1/result' || url.startsWith('/api/collisions/screen')) {
        return Promise.resolve(
          new Response(JSON.stringify(SAMPLE_SCREENING), {
            status: 200,
            headers: { 'Content-Type': 'application/json' },
          }),
        );
      }
      if (url.startsWith('/api/orbits/')) {
        return Promise.resolve(new Response(JSON.stringify({ detail: 'Optional offline' }), { status: 404 }));
      }
      return Promise.resolve(
        new Response(
          JSON.stringify({
            summary: { total_assessed: 1 },
            assessments: [
              {
                event_id: 'ev-abc12345',
                dataset_id: 'ds-12345678',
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
                  confidence_note: 'Fresh OMM elements across both objects.',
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
                scientific_limitations: ['Covariance unavailable'],
                algorithm_version: '4.1.0',
              },
            ],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        ),
      );
    });
    vi.stubGlobal('fetch', fetchMock);

    renderWithProvider(<ConjunctionsView satellites={[SAMPLE_RECORD]} />);

    fireEvent.click(screen.getByRole('button', { name: 'Run screening' }));

    await waitFor(() => {
      expect(screen.getByText('3.456 km')).toBeInTheDocument();
    });
    expect(screen.getByText('SCREEN_MANEUVER')).toBeInTheDocument();
    expect(screen.getByText('Unavailable (GP omits covariance)')).toBeInTheDocument();
  });

  it('supports Kessler Intelligence operational readiness, Handbook RAG search, and grounded answers', async () => {
    const ragResponse: KnowledgeRetrievalResponse = {
      evidence_contract_version: '1.0.0',
      original_query: 'covariance',
      normalized_query: 'covariance',
      query_intent: 'nasa_best_practice',
      actual_retrieval_mode: 'lexical_only',
      sufficiency_state: 'sufficient_evidence',
      degraded: false,
      warnings: [],
      evidence_items: [
        {
          evidence_id: 'evi-1',
          rank: 1,
          chunk_id: 'chk-1',
          final_score: 0.91,
          citation: {
            citation_id: 'cit-1',
            chunk_id: 'chk-1',
            doc_id: 'nasa_ca_handbook',
            doc_title: 'NASA CARA Best Practices',
            doc_version: 'rev2',
            source_authority: 'PRIMARY',
            document_type: 'handbook',
            official_url: 'https://nasa.gov',
            page_start: 42,
            page_end: 42,
            heading_path: ['Covariance'],
            supporting_text: 'Realism of state covariance directly governs probability of collision reliability.',
          },
        },
      ],
      omitted_relevant_count: 0,
      corpus_version: 'v1',
      processing_id: 'p1',
      index_id: 'i1',
      ranking_config_id: 'r1',
      embedding_model_id: 'none',
      reranker_model_id: null,
      timings_ms: { total_ms: 8 },
      served_from_cache: false,
    };

    const aiChatResponse: DecisionSupportResponse = {
      schema_version: '1.0',
      request_id: 'req-1',
      session_id: 'sess-1',
      context_version: 2,
      generated_at_utc: '2026-12-03T12:05:00Z',
      resolved_intent: 'satellite_status',
      outcome_status: 'succeeded',
      direct_answer: 'ISS (ZARYA) orbits at 418.2 km altitude with fresh OMM elements.',
      authoritative_facts: [
        {
          fact_id: 'F1',
          category: 'orbit',
          label: 'Altitude',
          value: '418.2',
          unit: 'km',
          numeric_value: 418.2,
          timestamp_utc: '2026-12-03T12:05:00Z',
          norad_id: 25544,
          source_service: 'orbit_service',
        },
      ],
      ai_interpretation: null,
      risk_summary: null,
      modeled_constraint_outcome: null,
      resolved_citations: [],
      suggested_next_steps: ['Check conjunctions for ISS'],
      missing_information: [],
      uncertainty_and_limitations: [],
      physics_completeness: 'complete',
      evidence_sufficiency: 'sufficient',
      validation_status: 'passed',
      is_abstention: false,
      warnings: [],
      error: null,
    };

    const fetchMock = vi.fn().mockImplementation((url: string) => {
      if (url === '/api/knowledge/retrieve') {
        return Promise.resolve(new Response(JSON.stringify(ragResponse), { status: 200 }));
      }
      if (url === '/api/ai/sessions') {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              session_id: 'sess-1',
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
        return Promise.resolve(new Response(JSON.stringify(aiChatResponse), { status: 200 }));
      }
      return Promise.reject(new Error(`Unexpected URL ${url}`));
    });
    vi.stubGlobal('fetch', fetchMock);

    renderWithProvider(
      <FlightDirectorView
        readiness={{
          status: 'ready',
          version: '0.2.0',
          total_tracked: 600,
          data_source_status: 'live',
          offline_mode: false,
          session_store_initialized: true,
        }}
        aiStatus={{
          llm: { enabled: true, provider: 'ollama', model_id: 'llama3.2' },
          active_sessions: 0,
          estimated_session_memory_bytes: 0,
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
        selectedRecord={SAMPLE_RECORD}
        selectedPosition={SAMPLE_POS}
      />,
    );

    expect(screen.getByText('ready (600 tracked)')).toBeInTheDocument();
    expect(screen.getByText('AI: llama3.2')).toBeInTheDocument();

    expect(screen.getByRole('heading', { name: 'Kessler Intelligence Console' })).toBeInTheDocument();
    expect(screen.queryByRole('tab', { name: 'Handbook search' })).toBeNull();
    const evidence = await retrieveKnowledgeEvidence({ query: 'covariance', top_k: 5, mode: 'lexical_only' });
    expect(evidence.evidence_items[0]!.citation.doc_title).toBe('NASA CARA Best Practices');
    aiChatResponse.resolved_citations = [evidence.evidence_items[0]!.citation];
    fireEvent.click(
      screen.getByRole('button', {
        name: /Summarize the current orbital state and data freshness/i,
      }),
    );

    await waitFor(() => {
      expect(screen.getByText('ISS (ZARYA) orbits at 418.2 km altitude with fresh OMM elements.')).toBeInTheDocument();
    });
    fireEvent.click(screen.getByText('NASA handbook references (1)').closest('summary')!);
    await waitFor(() => expect(screen.getByText(/NASA CARA Best Practices/)).toBeVisible());
  });

  it('retries partial rescreens and assesses with the complete event and dataset', async () => {
    const partial: CollisionScreenResponse = {
      ...SAMPLE_SCREENING,
      summary: { ...SAMPLE_SCREENING.summary, completeness: 'partial', eligible_pairs: 2001, fully_screened_pairs: 2000 },
    };
    const complete = {
      summary: { ...partial.summary, dataset_id: 'new-dataset', completeness: 'complete', fully_screened_pairs: 2001 },
      events: [{ ...partial.events[0]!, event_id: 'new-event', dataset_id: 'new-dataset' }],
    };
    const queries: URLSearchParams[] = [];
    const requests: unknown[] = [];
    vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
      if (url.startsWith('/api/collisions/screen?')) {
        queries.push(new URL(url, 'http://localhost').searchParams);
        return new Response(JSON.stringify(queries.length === 1 ? partial : complete));
      }
      if (url === '/api/maneuvers/assess') {
        requests.push(JSON.parse(String(init?.body)));
        return new Response(JSON.stringify({ detail: 'Manual optimization already running.' }), { status: 429 });
      }
      return new Response('{}', { status: 404 });
    }));
    function Harness() {
      const ctx = useMissionControl();
      return <><button onClick={() => ctx.setLatestScreening(partial)}>Seed partial</button><ManeuversView /></>;
    }
    renderWithProvider(<Harness />);
    fireEvent.click(screen.getByText('Seed partial'));
    fireEvent.click(await screen.findByText('Rescreen around TCA (6 h)'));
    await screen.findAllByText(/Rescreen remains partial/);
    fireEvent.click(screen.getByText('Rescreen around TCA (6 h)'));
    await waitFor(() => expect(screen.queryByText(/Incomplete parent screening/)).toBeNull());
    const start = Date.parse(queries[1]!.get('start_time')!);
    const tca = Date.parse(partial.events[0]!.tca_utc);
    expect(start).toBeLessThan(tca);
    expect(start + 6 * 3600_000).toBeGreaterThan(tca);
    expect(Object.fromEntries(queries[1]!)).toMatchObject({
      mode: 'single_vs_all', target_norad_id: '25544', horizon_hours: '6',
      threshold_km: '25', coarse_step_seconds: '60', limit: '100',
    });
    fireEvent.click(screen.getByRole('button', { name: 'Run assessment' }));
    await screen.findAllByText(/Manual optimization already running/);
    expect(requests).toEqual([expect.objectContaining({ conjunction_event_id: 'new-event', dataset_id: 'new-dataset' })]);
  });

  it('binds the selected satellite pair and offers rescreening after snapshot expiry', async () => {
    const event = SAMPLE_SCREENING.events[0]!;
    const pair: CollisionScreenResponse = {
      summary: { ...SAMPLE_SCREENING.summary, screening_mode: 'satellites_vs_satellites',
        horizon_hours: 24, threshold_km: 25, coarse_step_seconds: 60 },
      events: [{ ...event, object_b: { ...event.object_b, category: 'starlink' } }],
    };
    const sent: unknown[] = [];
    vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
      if (url === '/api/maneuvers/optimize') {
        sent.push(JSON.parse(String(init?.body)));
        return new Response(JSON.stringify({ detail: 'Original snapshot expired' }), { status: 410 });
      }
      return new Response('{}', { status: 404 });
    }));
    function Harness() {
      const ctx = useMissionControl();
      return <>
        <button onClick={() => { ctx.setLatestScreening(pair); ctx.setActiveTab('conjunctions'); }}>Load pair</button>
        <button onClick={() => ctx.setDatasetIdentity('new-live-catalog')}>Refresh catalog</button>
        {ctx.activeTab === 'maneuvers' ? <ManeuversView /> : <ConjunctionsView satellites={[SAMPLE_RECORD]} />}
      </>;
    }
    renderWithProvider(<Harness />);
    fireEvent.click(screen.getByText('Load pair'));
    fireEvent.click((await screen.findAllByRole('button', { name: 'Plan maneuver' }))[0]!);
    fireEvent.click(screen.getByText('Refresh catalog'));
    fireEvent.click(await screen.findByRole('button', { name: 'Optimize Maneuver' }));
    await waitFor(() => expect(sent).toEqual([expect.objectContaining({
      dataset_id: event.dataset_id, conjunction_event_id: event.event_id,
      target_norad_id: event.object_a.norad_cat_id, secondary_norad_id: event.object_b.norad_cat_id,
    })]));
    fireEvent.click(await screen.findByRole('button', { name: 'Rerun Screening' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Parameters' }));
    expect(screen.getByLabelText('Screening mode')).toHaveValue('satellites_vs_satellites');
  });

  it('renders ManeuversView outcome matrix, DOP853 single-burn simulation, and physics envelope', async () => {
    const assessmentResp: FinalManeuverAssessmentResponse = {
      result_id: 'res-9999',
      assessment_id: 'ass-1',
      conjunction_event_id: 'ev-abc12345',
      dataset_id: 'ds-12345678',
      evaluation_reference_time_utc: '2026-12-03T12:00:00Z',
      original_catalog_encounter: SAMPLE_SCREENING.events[0]!,
      original_risk_assessment: {} as never,
      optimization_status: 'converged',
      candidates_evaluated: 8,
      candidates_suitable: 3,
      selected_candidate: {
        candidate_id: 'cand-1',
        burn_time_utc: '2026-12-03T17:15:00Z',
        delta_v: {
          input_frame: 'rtn',
          radial_m_s: 0.0,
          along_track_m_s: 0.45,
          cross_track_m_s: 0.0,
          gcrs_x_m_s: 0.1,
          gcrs_y_m_s: 0.4,
          gcrs_z_m_s: 0.1,
          gcrs_vx_km_s: 0,
          gcrs_vy_km_s: 0,
          gcrs_vz_km_s: 0,
          magnitude_m_s: 0.45,
          magnitude_km_s: 0.00045,
        },
        post_maneuver_closest_approach: {
          tca_utc: '2026-12-03T18:30:02Z',
          tca_elapsed_seconds: 23402,
          minimum_separation_km: 19.2,
          relative_speed_km_s: 14.2,
          status: 'converged',
          refinement_iterations: 12,
          function_evaluations: 14,
          warnings: [],
        },
        nominal_reference_separation_km: 3.456,
        separation_improvement_km: 15.744,
        separation_improvement_fraction: 4.5,
        integration_status: 'succeeded',
        continuous_domain_status: 'valid',
        suitability_status: 'suitable',
        candidate_status: 'selected',
        is_pareto_optimal: true,
        not_yet_secondary_screened: false,
        function_evaluations: 14,
        computation_time_seconds: 0.3,
        warnings: [],
      },
      selected_burn_time_utc: '2026-12-03T17:15:00Z',
      selected_delta_v: {
        input_frame: 'rtn',
        radial_m_s: 0.0,
        along_track_m_s: 0.45,
        cross_track_m_s: 0.0,
        gcrs_x_m_s: 0.1,
        gcrs_y_m_s: 0.4,
        gcrs_z_m_s: 0.1,
        gcrs_vx_km_s: 0,
        gcrs_vy_km_s: 0,
        gcrs_vz_km_s: 0,
        magnitude_m_s: 0.45,
        magnitude_km_s: 0.00045,
      },
      original_tca_utc: '2026-12-03T18:30:00Z',
      maneuvered_tca_utc: '2026-12-03T18:30:02Z',
      representation_consistent_improvement_km: 15.744,
      secondary_screening: {
        screening_id: 'sec-1',
        finalist_ref_id: 'fin-1',
        candidate_id: 'cand-1',
        target_norad_id: 25544,
        burn_time_utc: '2026-12-03T17:15:00Z',
        delta_v: {
          input_frame: 'rtn',
          radial_m_s: 0.0,
          along_track_m_s: 0.45,
          cross_track_m_s: 0.0,
          gcrs_x_m_s: 0.1,
          gcrs_y_m_s: 0.4,
          gcrs_z_m_s: 0.1,
          gcrs_vx_km_s: 0,
          gcrs_vy_km_s: 0,
          gcrs_vz_km_s: 0,
          magnitude_m_s: 0.45,
          magnitude_km_s: 0.00045,
        },
        final_status: 'clear',
        capability_status: 'unverified_hypothetical',
        original_encounter_comparison: null,
        secondary_encounters: [],
        total_secondary_encounters_detected: 0,
        newly_introduced_count: 0,
        worsened_existing_count: 0,
        improved_existing_count: 0,
        conflict_count: 0,
        max_secondary_risk_score: null,
        max_secondary_risk_level: null,
        coverage: {
          objects_considered: 600,
          eligible_objects: 599,
          excluded_objects: 1,
          fully_assessed_objects: 599,
          partially_assessed_objects: 0,
          unexamined_objects: 0,
          broad_phase_time_seconds: 0.1,
          narrow_phase_time_seconds: 0.2,
          reconstruction_time_seconds: 0.1,
        },
        completeness: 'complete',
        reason_codes: [],
        expires_at_utc: '2026-12-04T12:00:00Z',
        warnings: [],
        scientific_limitations: [],
      },
      newly_introduced_encounters: [],
      worsened_existing_encounters: [],
      evaluated_finalist_outcomes: [],
      assessment_completeness: 'complete',
      catalog_coverage: null,
      screening_completeness: 'complete',
      candidate_suitability: 'suitable',
      final_status: 'screened_candidate_meets_modeled_constraints',
      capability_status: 'unverified_hypothetical',
      model_disagreement: {
        status: 'acceptable',
        note: 'DOP853 matches analytical propagation within 0.2 km.',
        warnings: [],
      },
      data_freshness: 'fresh',
      data_source_status: 'live',
      execution_time_seconds: 1.4,
      reason_codes: ['TARGET_SEPARATION_ACHIEVED'],
      expires_at_utc: '2026-12-04T12:00:00Z',
      warnings: [],
      scientific_limitations: [],
    };

    const simResp: ManeuverSimulationResult = {
      simulation_id: 'sim-1',
      context_id: 'ctx-1',
      dataset_id: 'ds-12345678',
      target_norad_id: 25544,
      target_object_name: 'ISS (ZARYA)',
      target_category: 'iss',
      conjunction_event_id: 'ev-abc12345',
      capability_status: 'unverified_hypothetical',
      maneuver_time_utc: '2026-12-03T17:15:00Z',
      evaluation_reference_time_utc: '2026-12-03T12:00:00Z',
      simulation_start_utc: '2026-12-03T17:15:00Z',
      simulation_end_utc: '2026-12-03T21:15:00Z',
      actual_completed_duration_seconds: 14400,
      validated_interval_end_seconds: 14400,
      initial_pre_maneuver_state: {
        timestamp_utc: '2026-12-03T17:15:00Z',
        position_gcrs_km: { x_km: 6780, y_km: 0, z_km: 0 },
        velocity_gcrs_km_s: { vx_km_s: 0, vy_km_s: 4.8, vz_km_s: 6.0, speed_km_s: 7.6837 },
      },
      initial_post_maneuver_state: {
        timestamp_utc: '2026-12-03T17:15:00Z',
        position_gcrs_km: { x_km: 6780, y_km: 0, z_km: 0 },
        velocity_gcrs_km_s: { vx_km_s: 0, vy_km_s: 4.80045, vz_km_s: 6.0, speed_km_s: 7.684 },
      },
      delta_v: assessmentResp.selected_delta_v!,
      baseline_numerical_trajectory: {
        timestamps_utc: ['2026-12-03T17:15:00Z'],
        positions_gcrs_km: [{ x_km: 6780, y_km: 0, z_km: 0 }],
        velocities_gcrs_km_s: [{ vx_km_s: 0, vy_km_s: 4.8, vz_km_s: 6.0, speed_km_s: 7.6837 }],
      },
      maneuvered_numerical_trajectory: {
        timestamps_utc: ['2026-12-03T17:15:00Z'],
        positions_gcrs_km: [{ x_km: 6780, y_km: 0, z_km: 0 }],
        velocities_gcrs_km_s: [{ vx_km_s: 0, vy_km_s: 4.80045, vz_km_s: 6.0, speed_km_s: 7.684 }],
      },
      sgp4_reference_trajectory: null,
      maneuver_induced_deviations: {
        max_position_diff_km: 12.4,
        final_position_diff_km: 12.4,
        tca_position_diff_km: 12.1,
        max_velocity_diff_km_s: 0.002,
        final_velocity_diff_km_s: 0.002,
        tca_velocity_diff_km_s: 0.001,
      },
      model_disagreement: {
        status: 'acceptable',
        note: 'Nominal fit',
        warnings: [],
      },
      numerical_diagnostics: {
        finite_state_valid: true,
        continuous_domain_status: 'valid',
        diagnostics_passed: true,
        convergence_verified: true,
        baseline_max_rel_energy_drift: 1e-11,
        baseline_max_rel_angmom_drift: 1e-12,
        maneuvered_max_rel_energy_drift: 1e-11,
        maneuvered_max_rel_angmom_drift: 1e-12,
        zero_dv_equivalence_verified: true,
        derivative_consistency_error_km_s: 1e-10,
        small_maneuver_near_resolution: false,
        warnings: [],
      },
      integration_status: 'completed',
      suitability_status: 'valid',
      orbital_epoch_utc: '2026-12-03T10:00:00Z',
      retrieved_at_utc: '2026-12-03T12:00:00Z',
      data_source_status: 'live',
      freshness: 'fresh',
      warnings: [],
      scientific_limitations: [],
    };

    const previews: Record<string, unknown>[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === '/api/maneuvers/optimize') {
          return Promise.resolve(new Response(JSON.stringify({
            dataset_id: assessmentResp.dataset_id, selected_balanced: assessmentResp.selected_candidate,
            all_candidates: [assessmentResp.selected_candidate], status: 'suitable_candidates_found',
            warnings: [], candidates_evaluated: 1, candidates_suitable: 1,
            search_evidence: {
              requested: JSON.parse(String(init?.body)), dynamics: 'central_plus_j2', demonstration: true,
              assessment_end_utc: '2026-12-03T22:15:00Z', candidate_limit: 48, burn_times_tested: 1,
              omitted_dimensions: [], outcomes: { suitable_target_met: 1 }, freshness: ['fresh', 'fresh'],
            },
          })));
        }
        if (url === '/api/maneuvers/assess') {
          return Promise.resolve(new Response(JSON.stringify(assessmentResp), { status: 200 }));
        }
        if (url === '/api/maneuvers/simulate') {
          previews.push(JSON.parse(String(init?.body)));
          if (previews.length === 2) {
            return Promise.resolve(new Response(JSON.stringify({ detail: 'Burn window expired.' }), { status: 422 }));
          }
          return Promise.resolve(new Response(JSON.stringify(simResp), { status: 200 }));
        }
        return Promise.resolve(new Response(JSON.stringify({ detail: 'Optional offline' }), { status: 404 }));
      }),
    );

    function Harness() {
      const ctx = useMissionControl();
      return (
        <>
          <button type="button" onClick={() => ctx.setLatestScreening(SAMPLE_SCREENING)}>
            Seed Screening
          </button>
          <ManeuversView />
        </>
      );
    }

    renderWithProvider(<Harness />);
    fireEvent.click(screen.getByRole('button', { name: 'Seed Screening' }));

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Run assessment' })).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: 'Run assessment' }));
    await waitFor(() => {
      expect(screen.getByText('+15.744 km')).toBeInTheDocument();
    });
    expect(screen.getByText('TARGET_SEPARATION_ACHIEVED')).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText('12.40 km')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: /Physics envelope/i }));
    await waitFor(() => {
      expect(screen.getByText(/Maneuver Verification Envelope/i)).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole('button', { name: 'Optimize Maneuver' }));
    await screen.findByText(/Trajectory preview unavailable.*Burn window expired/);
    expect(screen.getByText(/Unscreened optimization/)).toBeInTheDocument();
    expect(screen.queryByText('Assessment outcome')).toBeNull();
    expect(previews).toHaveLength(2);
    expect(previews[1]).toMatchObject({
      dataset_id: assessmentResp.dataset_id, conjunction_event_id: assessmentResp.conjunction_event_id,
      maneuver_time_utc: assessmentResp.selected_candidate!.burn_time_utc, horizon_hours: 5,
      dynamics_model: 'central_plus_j2',
    });
    expect(previews[1]!.delta_v).toEqual({ radial_m_s: 0, along_track_m_s: 0.45, cross_track_m_s: 0 });
  });

  it('renders Earth Globe cockpit and dedicated Analytics orbital regime workspace', async () => {
    const posMap = new Map<number, OrbitalPosition>([[25544, SAMPLE_POS]]);

    function OverviewHarness() {
      const ctx = useMissionControl();
      return (
        <>
          <button type="button" onClick={() => ctx.selectSatellite(25544)}>
            Select ISS
          </button>
          <OverviewShowcase
            summary={SAMPLE_SUMMARY}
            satellites={[SAMPLE_RECORD]}
            positions={[SAMPLE_POS]}
            positionsByNorad={posMap}
            selectedLimitCount={100}
            totalAvailableForPropagation={600}
            successfulPropagationCount={1}
            failedPropagationCount={0}
            warnings={[]}
            satellitesLoading={false}
            satellitesError={false}
            selectedRecord={SAMPLE_RECORD}
            selectedBatchPos={SAMPLE_POS}
            singlePosition={undefined}
            singlePositionError={null}
            trajectory={undefined}
            secondaryTrajectory={undefined}
            trajectoryLoading={false}
            trajectoryError={null}
            offlineMode={false}
            searchInputRef={{ current: null }}
          />
        </>
      );
    }

    renderWithProvider(<OverviewHarness />);

    // Both left Catalog and right Inspector start closed until user acts
    expect(screen.getByRole('button', { name: /Objects/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /View/i })).toBeInTheDocument();
    expect(screen.queryByText('418.4 km')).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Select ISS' }));
    expect(screen.getAllByText('418.4 km').length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('Latitude')).toBeInTheDocument();
    expect(screen.getByText('Longitude')).toBeInTheDocument();
    cleanup();

    renderWithProvider(
      <AnalyticsView
        summary={SAMPLE_SUMMARY}
        satellites={[SAMPLE_RECORD]}
        positions={[SAMPLE_POS]}
        positionsByNorad={posMap}
      />,
    );

    expect(screen.getByText('LEO altitude shells (km)')).toBeInTheDocument();
    expect(screen.getByText('OMM element age & catalog freshness (hours)')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Export CSV' })).toBeInTheDocument();
  });

  it('renders ReportsView empty prompt and printable engineering dossier when seeded', () => {
    const printSpy = vi.spyOn(window, 'print').mockImplementation(() => {});

    const dossierAssessment: FinalManeuverAssessmentResponse = {
      result_id: 'res-dos-1',
      assessment_id: 'ass-dos-1',
      conjunction_event_id: 'ev-abc12345',
      dataset_id: 'ds-12345678',
      evaluation_reference_time_utc: '2026-12-03T12:00:00Z',
      original_catalog_encounter: SAMPLE_SCREENING.events[0]!,
      original_risk_assessment: {} as never,
      optimization_status: 'converged',
      candidates_evaluated: 4,
      candidates_suitable: 1,
      selected_candidate: null,
      selected_burn_time_utc: '2026-12-03T17:15:00Z',
      selected_delta_v: {
        input_frame: 'rtn',
        radial_m_s: 0.0,
        along_track_m_s: 0.45,
        cross_track_m_s: 0.0,
        gcrs_x_m_s: 0.1,
        gcrs_y_m_s: 0.4,
        gcrs_z_m_s: 0.1,
        gcrs_vx_km_s: 0,
        gcrs_vy_km_s: 0,
        gcrs_vz_km_s: 0,
        magnitude_m_s: 0.45,
        magnitude_km_s: 0.00045,
      },
      original_tca_utc: '2026-12-03T18:30:00Z',
      maneuvered_tca_utc: '2026-12-03T18:30:02Z',
      representation_consistent_improvement_km: 12.2,
      secondary_screening: {
        screening_id: 'sec-dos-1',
        finalist_ref_id: 'fin-dos-1',
        candidate_id: 'cand-dos-1',
        target_norad_id: 25544,
        burn_time_utc: '2026-12-03T17:15:00Z',
        delta_v: {
          input_frame: 'rtn',
          radial_m_s: 0.0,
          along_track_m_s: 0.45,
          cross_track_m_s: 0.0,
          gcrs_x_m_s: 0.1,
          gcrs_y_m_s: 0.4,
          gcrs_z_m_s: 0.1,
          gcrs_vx_km_s: 0,
          gcrs_vy_km_s: 0,
          gcrs_vz_km_s: 0,
          magnitude_m_s: 0.45,
          magnitude_km_s: 0.00045,
        },
        final_status: 'clear',
        capability_status: 'unverified_hypothetical',
        original_encounter_comparison: null,
        secondary_encounters: [],
        total_secondary_encounters_detected: 0,
        newly_introduced_count: 0,
        worsened_existing_count: 0,
        improved_existing_count: 0,
        conflict_count: 0,
        max_secondary_risk_score: null,
        max_secondary_risk_level: null,
        coverage: {
          objects_considered: 600,
          eligible_objects: 599,
          excluded_objects: 1,
          fully_assessed_objects: 599,
          partially_assessed_objects: 0,
          unexamined_objects: 0,
          broad_phase_time_seconds: 0.1,
          narrow_phase_time_seconds: 0.2,
          reconstruction_time_seconds: 0.1,
        },
        completeness: 'complete',
        reason_codes: [],
        expires_at_utc: '2026-12-04T12:00:00Z',
        warnings: [],
        scientific_limitations: [],
      },
      newly_introduced_encounters: [],
      worsened_existing_encounters: [],
      evaluated_finalist_outcomes: [],
      assessment_completeness: 'complete',
      catalog_coverage: null,
      screening_completeness: 'complete',
      candidate_suitability: 'suitable',
      final_status: 'screened_candidate_meets_modeled_constraints',
      capability_status: 'unverified_hypothetical',
      model_disagreement: { status: 'acceptable', note: 'Nominal agreement', warnings: [] },
      data_freshness: 'fresh',
      data_source_status: 'live',
      execution_time_seconds: 1.1,
      reason_codes: ['TARGET_SEPARATION_ACHIEVED'],
      expires_at_utc: '2026-12-04T12:00:00Z',
      warnings: [],
      scientific_limitations: [],
    };

    function ReportsHarness() {
      const ctx = useMissionControl();
      return (
        <>
          <button
            type="button"
            onClick={() => {
              ctx.setLatestScreening(SAMPLE_SCREENING);
              ctx.setLatestManeuverAssessment(dossierAssessment);
              ctx.setManeuverLink({ resultId: dossierAssessment.result_id,
                conjunctionEventId: dossierAssessment.conjunction_event_id, datasetId: dossierAssessment.dataset_id });
            }}
          >
            Populate Dossier
          </button>
          <button onClick={() => ctx.setConjunctionContext({ ...ctx.conjunctionContext,
            eventId: 'other-encounter', datasetId: dossierAssessment.dataset_id })}>Switch encounter</button>
          <span>{ctx.maneuverLink.resultId ?? 'No bound study'}</span>
          <ReportsView summary={SAMPLE_SUMMARY} />
        </>
      );
    }

    renderWithProvider(<ReportsHarness />);
    expect(screen.getByText('No verified screening or maneuver results yet')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Populate Dossier' }));
    expect(screen.getByText('Verified Orbital Analysis Dossier')).toBeInTheDocument();
    expect(screen.getByText('unverified_hypothetical (approved: false)')).toBeInTheDocument();
    expect(screen.getByText(/Probability of Collision \(Pc\) is unavailable/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Print dossier/i }));
    expect(printSpy).toHaveBeenCalledTimes(1);
    printSpy.mockRestore();
    expect(screen.getByText(dossierAssessment.result_id)).toBeInTheDocument();
    fireEvent.click(screen.getByText('Switch encounter'));
    expect(screen.getByText('No bound study')).toBeInTheDocument();
    expect(screen.queryByText(/Maneuver dataset/)).toBeNull();
  });

  it('supports CommandPalette keyboard toggle (Ctrl+K), NORAD search, and navigation', () => {
    function PaletteHarness() {
      const ctx = useMissionControl();
      return (
        <>
          <span data-testid="active-tab">{ctx.activeTab}</span>
          <span data-testid="selected-norad">{String(ctx.selectedNoradId)}</span>
          <CommandPalette satellites={[SAMPLE_RECORD]} />
        </>
      );
    }

    renderWithProvider(<PaletteHarness />);
    fireEvent.keyDown(window, { key: 'k', ctrlKey: true });

    const searchInput = screen.getByLabelText('Command palette search');
    expect(searchInput).toBeInTheDocument();

    fireEvent.change(searchInput, { target: { value: '25544' } });
    fireEvent.click(screen.getByRole('button', { name: /ISS \(ZARYA\)/i }));

    expect(screen.getByTestId('selected-norad')).toHaveTextContent('25544');
    expect(screen.getByTestId('active-tab')).toHaveTextContent('earth-orbit');
  });

  it('handles HTTP 410 expired maneuver lease verification and calm no_suitable_candidate state', async () => {
    const expiredAssessment: FinalManeuverAssessmentResponse = {
      result_id: 'res-expired-1',
      search_evidence: {
        requested: {
          conjunction_event_id: 'ev-abc12345', target_norad_id: 25544, secondary_norad_id: 34454,
          burn_window_start_utc: '2026-12-03T17:15:00Z', burn_window_end_utc: '2026-12-03T18:15:00Z',
          evaluation_horizon_hours: 4, min_delta_v_m_s: 0.05, max_delta_v_m_s: 2, target_separation_km: 15,
          search_profile: 'default', max_candidates: 8, max_wall_clock_seconds: 25,
        },
        dynamics: 'central_plus_j2', demonstration: true, effective_start_utc: '2026-12-03T17:15:00Z',
        assessment_end_utc: '2026-12-03T22:15:00Z', candidate_limit: 48, burn_times_tested: 3,
        omitted_dimensions: [], outcomes: { suitable_below_target: 8 }, freshness: ['fresh','fresh'],
        best_valid_minimum_km: 12,
      },
      assessment_id: 'ass-exp-1',
      conjunction_event_id: 'ev-abc12345',
      dataset_id: 'ds-12345678',
      evaluation_reference_time_utc: '2026-12-03T12:00:00Z',
      original_catalog_encounter: SAMPLE_SCREENING.events[0]!,
      original_risk_assessment: {} as never,
      optimization_status: 'no_suitable_candidate',
      candidates_evaluated: 8,
      candidates_suitable: 0,
      selected_candidate: null,
      selected_delta_v: null,
      selected_burn_time_utc: null,
      original_tca_utc: '2026-12-03T18:30:00Z',
      maneuvered_tca_utc: null,
      representation_consistent_improvement_km: null,
      secondary_screening: null,
      newly_introduced_encounters: [],
      worsened_existing_encounters: [],
      evaluated_finalist_outcomes: [],
      assessment_completeness: 'complete',
      catalog_coverage: null,
      screening_completeness: 'complete',
      candidate_suitability: 'none_suitable',
      final_status: 'no_suitable_candidate',
      capability_status: 'unverified_hypothetical',
      model_disagreement: { status: 'acceptable', note: 'Nominal', warnings: [] },
      data_freshness: 'fresh',
      data_source_status: 'live',
      execution_time_seconds: 0.9,
      reason_codes: ['NO_SUITABLE_CANDIDATE'],
      expires_at_utc: '2026-12-04T12:00:00Z',
      warnings: [],
      scientific_limitations: [],
    };

    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((url: string) => {
        if (url === '/api/maneuvers/results/res-expired-1') {
          return Promise.resolve(new Response(JSON.stringify({ detail: 'Result expired' }), { status: 410 }));
        }
        return Promise.resolve(new Response(JSON.stringify({ detail: 'Not found' }), { status: 404 }));
      }),
    );

    function ExpiredHarness() {
      const ctx = useMissionControl();
      return (
        <>
          <button
            type="button"
            onClick={() => {
              ctx.setLatestScreening(SAMPLE_SCREENING);
              ctx.setLatestManeuverAssessment(expiredAssessment);
            }}
          >
            Seed Expired Study
          </button>
          <ManeuversView />
        </>
      );
    }

    renderWithProvider(<ExpiredHarness />);
    fireEvent.click(screen.getByRole('button', { name: 'Seed Expired Study' }));

    expect(screen.getByText('No suitable candidate found within the tested parameters')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Verify lease/i }));
    await waitFor(() => {
      expect(screen.getByText(/expired \(410\)\. Re-run assessment to refresh cache\./i)).toBeInTheDocument();
    });
    expect(screen.getByRole('button', { name: /Re-run assessment/i })).toBeInTheDocument();
    expect(screen.getByText('Suggested Parameter Changes')).toBeInTheDocument();
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true);
    fireEvent.click(screen.getByRole('button', { name: 'Apply' }));
    expect(screen.getByLabelText('Max candidates')).toHaveValue(16);
    fireEvent.change(screen.getByLabelText('Max candidates'), { target: { value: '8' } });
    fireEvent.click(screen.getByRole('button', { name: 'Apply and Rerun' }));
    expect(screen.getByLabelText('Max candidates')).toHaveValue(16);
    expect(screen.getByRole('button', { name: /Assessing/i })).toBeDisabled();
    await waitFor(() => expect(screen.getByRole('button', { name: 'Run assessment' })).toBeEnabled());
    const runs = vi.mocked(fetch).mock.calls.filter(([url]) => url === '/api/maneuvers/assess');
    expect(runs).toHaveLength(1);
    expect(JSON.parse(String(runs[0]?.[1]?.body)).max_candidates).toBe(16);
    expect(screen.getByText(/Previous results/)).toBeInTheDocument();
    confirm.mockRestore();
    for (const minutes of [75, 90, 120, 360, 540]) {
      fireEvent.click(screen.getByRole('button', { name: '-' + minutes + 'm' }));
      expect(screen.getByLabelText('Burn window start (UTC)')).toHaveValue(
        new Date(Date.parse(expiredAssessment.original_tca_utc) - minutes * 60000).toISOString());
    }
    expect(screen.queryByRole('button', { name: '-720m' })).toBeNull();
  });

  it('reconciles HTTP 409 session version conflict cleanly in FlightDirectorView', async () => {
    let chatCalls = 0;
    const recoveredResponse: DecisionSupportResponse = {
      schema_version: '1.0',
      request_id: 'req-409-ok',
      session_id: 'sess-409',
      context_version: 3,
      generated_at_utc: '2026-12-03T12:05:00Z',
      resolved_intent: 'satellite_status',
      outcome_status: 'succeeded',
      direct_answer: 'Recovered session answer from server facts.',
      authoritative_facts: [
        {
          fact_id: 'F1',
          category: 'catalog',
          label: 'Tracked objects',
          value: '600',
          unit: 'objects',
          numeric_value: 600,
          timestamp_utc: '2026-12-03T12:05:00Z',
          norad_id: 25544,
          source_service: 'catalog_service',
        },
      ],
      ai_interpretation: null,
      risk_summary: null,
      modeled_constraint_outcome: null,
      resolved_citations: [],
      suggested_next_steps: [],
      missing_information: [],
      uncertainty_and_limitations: [],
      physics_completeness: 'partial',
      evidence_sufficiency: 'sufficient',
      validation_status: 'passed',
      is_abstention: false,
      warnings: [],
      error: null,
    };

    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === '/api/ai/sessions' && init?.method === 'POST') {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                session_id: 'sess-409',
                context_version: 1,
                created_at_utc: '2026-12-03T12:00:00Z',
                expires_at_utc: '2026-12-03T14:00:00Z',
                security_note: 'local',
              }),
              { status: 201 },
            ),
          );
        }
        if (url === '/api/ai/sessions/sess-409') {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                session_id: 'sess-409',
                context_version: 2,
                created_at_utc: '2026-12-03T12:00:00Z',
                expires_at_utc: '2026-12-03T14:00:00Z',
                security_note: 'local',
              }),
              { status: 200 },
            ),
          );
        }
        if (url === '/api/ai/chat') {
          chatCalls += 1;
          if (chatCalls === 1) {
            return Promise.resolve(new Response(JSON.stringify({ detail: 'Context version stale' }), { status: 409 }));
          }
          return Promise.resolve(new Response(JSON.stringify(recoveredResponse), { status: 200 }));
        }
        return Promise.resolve(new Response(JSON.stringify({ detail: 'Optional' }), { status: 404 }));
      }),
    );

    renderWithProvider(
      <FlightDirectorView
        readiness={{
          status: 'ready',
          version: '0.2.0',
          total_tracked: 600,
          data_source_status: 'live',
          offline_mode: false,
          session_store_initialized: true,
        }}
        aiStatus={{
          llm: { enabled: false, provider: 'ollama', model_id: 'disabled' },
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
        selectedRecord={SAMPLE_RECORD}
        selectedPosition={SAMPLE_POS}
      />,
    );

    fireEvent.click(
      screen.getByRole('button', {
        name: /Summarize the current orbital state and data freshness/i,
      }),
    );

    await waitFor(() => {
      expect(screen.getByText(/Synced context version to v2 and resubmitted\./i)).toBeInTheDocument();
    });
    expect(screen.getByText('Recovered session answer from server facts.')).toBeInTheDocument();
    expect(screen.getByText(/AI narration skipped or unavailable\./i)).toBeInTheDocument();
  });

  it('renders separate LandingView intro page without progress bars, keeps looping video, and navigates back via CTA', () => {
    function LandingHarness() {
      const ctx = useMissionControl();
      return (
        <>
          <span data-testid="landing-tab">{ctx.activeTab}</span>
          <button type="button" onClick={() => ctx.setActiveTab('landing')}>
            Open Intro
          </button>
          <LandingView
            summary={SAMPLE_SUMMARY}
            satellites={[SAMPLE_RECORD]}
            positions={[SAMPLE_POS]}
            offlineMode={false}
          />
        </>
      );
    }

    renderWithProvider(<LandingHarness />);
    expect(screen.getByTestId('landing-tab')).toHaveTextContent('earth-orbit');
    fireEvent.click(screen.getByRole('button', { name: 'Open Intro' }));
    expect(screen.getByTestId('landing-tab')).toHaveTextContent('landing');

    expect(screen.getByText('10 February 2009.')).toBeInTheDocument();
    expect(screen.getByText('Every fragment became another object to avoid.')).toBeInTheDocument();
    expect(screen.getByText(/Kessler syndrome/i)).toBeInTheDocument();
    expect(screen.getByText(/Kessler tracks 600 of them\./i)).toBeInTheDocument();

    expect(screen.queryByText(/NASA's Scientific Visualization Studio/i)).not.toBeInTheDocument();
    expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Skip to app' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Pause video' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Play video' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Skip video' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Still view/i })).not.toBeInTheDocument();

    const videoStage = document.getElementById('landing-video-stage');
    expect(videoStage?.querySelectorAll('button')).toHaveLength(0);
    expect(videoStage?.querySelector('video')).toHaveAttribute('loop');

    fireEvent.click(screen.getByRole('button', { name: 'Enter orbital picture' }));
    expect(screen.getByTestId('landing-tab')).toHaveTextContent('earth-orbit');
  });

  it('activates landing still mode automatically when prefers-reduced-motion is enabled', () => {
    renderWithProvider(
      <MotionConfig reducedMotion="always">
        <LandingView
          summary={SAMPLE_SUMMARY}
          satellites={[SAMPLE_RECORD]}
          positions={[SAMPLE_POS]}
          offlineMode={false}
          renderGlobe={false}
        />
      </MotionConfig>,
    );
    const videoStage = document.getElementById('landing-video-stage');
    expect(videoStage?.querySelector('video')).toBeNull();
    expect(videoStage?.querySelector('img')).toHaveAttribute('src', '/media/all_trackable_poster.jpg');
    expect(videoStage?.querySelectorAll('button')).toHaveLength(0);
    expect(screen.getAllByText('One collision can make more.').length).toBeGreaterThanOrEqual(2);
  });

  it('batch-assesses all 105 screened conjunction events in chunks of 100 so risk tier totals match', async () => {
    const baseEvent = SAMPLE_SCREENING.events[0]!;
    const events105 = Array.from({ length: 105 }, (_, idx) => ({
      ...baseEvent,
      event_id: `ev-batch-${idx}`,
      minimum_separation_km: 1.5 + idx * 0.1,
    }));
    const largeScreening: CollisionScreenResponse = {
      ...SAMPLE_SCREENING,
      summary: {
        ...SAMPLE_SCREENING.summary,
        total_events_detected: 105,
        retained_events: 105,
        returned_events: 105,
      },
      events: events105,
    };

    const assessBatchSizes: number[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === '/api/collisions/jobs') {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                job_id: 'job-large-1',
                status: 'completed',
                deduplicated: false,
                queue_position: null,
                progress: { stage: 'completed', completed_units: 1, total_units: 1, percent: 100, indeterminate: false, updated_at_utc: '2026-12-03T12:00:00Z' },
                elapsed_execution_seconds: 0.1,
                queue_wait_seconds: 0,
                created_at_utc: '2026-12-03T12:00:00Z',
                started_at_utc: '2026-12-03T12:00:00Z',
                updated_at_utc: '2026-12-03T12:00:00Z',
                completed_at_utc: '2026-12-03T12:00:00Z',
                expires_at_utc: null,
                dataset_id: 'ds-12345678',
                resolved_reference_time_utc: '2026-12-03T12:00:00Z',
                summary: largeScreening.summary,
                diagnostics: null,
                error: null,
              }),
              { status: 200, headers: { 'Content-Type': 'application/json' } },
            ),
          );
        }
        if (url === '/api/collisions/jobs/job-large-1/result' || url.startsWith('/api/collisions/screen')) {
          return Promise.resolve(
            new Response(JSON.stringify(largeScreening), {
              status: 200,
              headers: { 'Content-Type': 'application/json' },
            }),
          );
        }
        if (url === '/api/risk/assess') {
          const body = JSON.parse(String(init?.body ?? '{}')) as { conjunction_event_ids?: string[] };
          const ids = body.conjunction_event_ids ?? [];
          assessBatchSizes.push(ids.length);
          const assessments = ids.map((id, i) => ({
            event_id: id,
            dataset_id: 'ds-12345678',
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
            risk_score: i % 3 === 0 ? 78 : i % 3 === 1 ? 52 : 18,
            risk_classification: i % 3 === 0 ? 'HIGH' : i % 3 === 1 ? 'MODERATE' : 'LOW',
            score_contributions: {
              separation_score: 70,
              urgency_score: 60,
              relative_velocity_score: 50,
              total_score: 64,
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
              confidence_note: 'Fresh OMM elements across both objects.',
            },
            primary_factors: ['Close miss distance'],
            recommended_priority: 'ROUTINE_WATCH',
            recommended_action: {
              action_code: 'MONITOR',
              urgency_tier: 'LOW',
              requires_data_verification: false,
              requires_additional_validation: false,
              summary: 'Continue orbital tracking.',
            },
            warnings: [],
            scientific_limitations: ['Covariance unavailable'],
            algorithm_version: '4.1.0',
          }));
          return Promise.resolve(
            new Response(
              JSON.stringify({ summary: { total_assessed: assessments.length }, assessments }),
              { status: 200, headers: { 'Content-Type': 'application/json' } },
            ),
          );
        }
        return Promise.resolve(new Response(JSON.stringify({ detail: 'Optional offline' }), { status: 404 }));
      }),
    );

    renderWithProvider(<ConjunctionsView satellites={[SAMPLE_RECORD]} />);
    fireEvent.click(screen.getByRole('button', { name: 'Run screening' }));

    await waitFor(() => {
      expect(assessBatchSizes).toEqual([100, 5]);
    });
    expect(screen.getByRole('button', { name: 'All (105)' })).toBeInTheDocument();
    // 100 / 3 => 34 HIGH, 33 MOD, 33 LOW; + 5 => 2 HIGH, 2 MOD, 1 LOW => 36 HIGH, 35 MOD, 34 LOW = 105
    await waitFor(() => {
      expect(screen.getByText('36')).toBeInTheDocument();
      expect(screen.getByText('35')).toBeInTheDocument();
      expect(screen.getByText('34')).toBeInTheDocument();
    });
  });

  it('widens ManeuversView quick-screen from 24h to 72h when 24h returns zero spacecraft pairs', async () => {
    const horizonsRequested: number[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((url: string) => {
        if (url.startsWith('/api/collisions/screen')) {
          const parsed = new URL(url, 'http://localhost');
          const horizon = Number(parsed.searchParams.get('horizon_hours'));
          horizonsRequested.push(horizon);
          if (horizon === 24) {
            return Promise.resolve(
              new Response(
                JSON.stringify({
                  ...SAMPLE_SCREENING,
                  summary: { ...SAMPLE_SCREENING.summary, returned_events: 0, retained_events: 0, total_events_detected: 0 },
                  events: [],
                }),
                { status: 200, headers: { 'Content-Type': 'application/json' } },
              ),
            );
          }
          return Promise.resolve(
            new Response(
              JSON.stringify({
                ...SAMPLE_SCREENING,
                summary: { ...SAMPLE_SCREENING.summary, horizon_hours: 72 },
              }),
              { status: 200, headers: { 'Content-Type': 'application/json' } },
            ),
          );
        }
        return Promise.resolve(new Response(JSON.stringify({ detail: 'Optional offline' }), { status: 404 }));
      }),
    );

    renderWithProvider(<ManeuversView />);
    fireEvent.click(screen.getByRole('button', { name: 'Quick-screen spacecraft pairs (50 km)' }));

    await waitFor(() => {
      expect(horizonsRequested).toEqual([24, 72]);
    });
    await waitFor(() => {
      expect(screen.getByRole('heading', { name: 'Avoidance trajectory laboratory' })).toBeInTheDocument();
    });
  });

  it('hides ClockControlsBar until an object is selected, shows control hints when selected, and keeps mission binding controls accessible', () => {
    function ClockAndFlightHarness() {
      const ctx = useMissionControl();
      return (
        <>
          <button type="button" onClick={() => ctx.selectSatellite(25544)}>
            Select ISS target
          </button>
          <button type="button" onClick={() => ctx.clearSelection()}>
            Clear target
          </button>
          <ClockControlsBar offlineMode={true} />
          <FlightDirectorView
            readiness={{
              status: 'ready',
              version: '0.1.0',
              total_tracked: 600,
              data_source_status: 'cached',
              offline_mode: true,
              session_store_initialized: true,
            }}
            aiStatus={{
              llm: { enabled: false, provider: 'ollama', model_id: 'disabled' },
              active_sessions: 0,
              estimated_session_memory_bytes: 0,
              session_store_initialized: true,
            }}
            knowledgeStatus={{
              state: 'unindexed',
              corpus_version: null,
              processing_id: null,
              index_id: null,
              eligible_chunks_count: 0,
              embedding_model_provisioned: false,
              reranker_model_provisioned: false,
              models_loaded: false,
              warnings: [],
            }}
          />
        </>
      );
    }

    renderWithProvider(<ClockAndFlightHarness />);

    expect(screen.queryByRole('button', { name: 'Real-time' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Fixed demo' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Playback' })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Select ISS target' }));

    const realtimeBtn = screen.getByRole('button', { name: 'Real-time' });
    const fixedDemoBtn = screen.getByRole('button', { name: 'Fixed demo' });
    const playbackBtn = screen.getByRole('button', { name: 'Playback' });
    expect(realtimeBtn).not.toBeDisabled();
    expect(fixedDemoBtn).not.toBeDisabled();
    expect(playbackBtn).toBeDisabled();
    expect(realtimeBtn).toHaveAttribute(
      'title',
      'Track live UTC using SGP4 on cached orbital elements (live CelesTrak sync paused offline)',
    );
    expect(playbackBtn).toHaveAttribute('title', 'Waiting for selected object trajectory to enable playback');
    fireEvent.click(fixedDemoBtn);
    expect(fixedDemoBtn).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(realtimeBtn);
    expect(realtimeBtn).toHaveAttribute('aria-pressed', 'true');

    fireEvent.click(screen.getByRole('button', { name: 'Clear target' }));
    expect(screen.queryByRole('button', { name: 'Real-time' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Fixed demo' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Playback' })).not.toBeInTheDocument();

    expect(screen.getByRole('heading', { name: 'Mission bindings' })).toBeVisible();
    expect(screen.queryByRole('tab', { name: 'Handbook search' })).toBeNull();
    for (const name of [/Include NASA handbook excerpts/, /Include AI summary/]) {
      const control = screen.getByRole('checkbox', { name });
      expect(control).toBeChecked();
      fireEvent.click(control);
      expect(control).not.toBeChecked();
      fireEvent.click(control);
      expect(control).toBeChecked();
    }
    expect(screen.getByRole('button', { name: 'Reset' })).toHaveAttribute(
      'title',
      'Start a Kessler Intelligence query before resetting session context',
    );
  });

  it('keeps standalone Objects pill styling intact and surfaces maneuverable all_pairs events plus 422 recovery', async () => {
    const posMap = new Map([[SAMPLE_RECORD.norad_cat_id, SAMPLE_POS]]);
    renderWithProvider(
      <OverviewShowcase
        summary={SAMPLE_SUMMARY}
        satellites={[SAMPLE_RECORD]}
        positions={[SAMPLE_POS]}
        positionsByNorad={posMap}
        selectedLimitCount={100}
        totalAvailableForPropagation={600}
        successfulPropagationCount={1}
        failedPropagationCount={0}
        warnings={[]}
        satellitesLoading={false}
        satellitesError={false}
        selectedRecord={undefined}
        selectedBatchPos={undefined}
        singlePosition={undefined}
        singlePositionError={null}
        trajectory={undefined}
        secondaryTrajectory={undefined}
        trajectoryLoading={false}
        trajectoryError={null}
        offlineMode={false}
        searchInputRef={{ current: null }}
      />,
    );

    const objectsBtn = screen.getByRole('button', { name: /Objects/i });
    fireEvent.click(objectsBtn);
    expect(objectsBtn).toHaveClass('glass-active-pill-standalone');
    cleanup();

    const baseEv = SAMPLE_SCREENING.events[0]!;
    const passiveEv1 = {
      ...baseEv,
      event_id: 'ev-deb-1',
      minimum_separation_km: 1.25,
      object_a: { ...baseEv.object_b, norad_cat_id: 34001, object_name: 'COSMOS 2251 DEB A', category: 'debris' as const },
      object_b: { ...baseEv.object_b, norad_cat_id: 34002, object_name: 'COSMOS 2251 DEB B', category: 'debris' as const },
    };
    const passiveEv2 = {
      ...passiveEv1,
      event_id: 'ev-deb-2',
      minimum_separation_km: 2.1,
    };
    const maneuverEv = {
      ...baseEv,
      event_id: 'ev-starlink-1',
      minimum_separation_km: 12.49,
      object_a: { ...baseEv.object_b, norad_cat_id: 34003, object_name: 'COSMOS 2251 DEB C', category: 'debris' as const },
      object_b: { ...baseEv.object_a, norad_cat_id: 44714, object_name: 'STARLINK-1039', category: 'starlink' as const },
    };

    const screenCalls: string[] = [];
    let forceWorkload422 = false;
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === '/api/collisions/jobs') {
          const body = JSON.parse(String(init?.body ?? '{}')) as { mode?: string; limit?: number; coarse_step_seconds?: number };
          screenCalls.push(`mode=${body.mode ?? ''}&limit=${body.limit ?? ''}&coarse_step_seconds=${body.coarse_step_seconds ?? ''}`);
          if (forceWorkload422 && body.coarse_step_seconds === 60) {
            return Promise.resolve(
              new Response(
                JSON.stringify({ detail: 'Coarse pair-interval workload exceeds limit (450000000).' }),
                { status: 422, headers: { 'Content-Type': 'application/json' } },
              ),
            );
          }
          return Promise.resolve(
            new Response(
              JSON.stringify({
                job_id: 'job-workload-1',
                status: 'completed',
                deduplicated: false,
                queue_position: null,
                progress: { stage: 'completed', completed_units: 1, total_units: 1, percent: 100, indeterminate: false, updated_at_utc: '2026-12-03T12:00:00Z' },
                elapsed_execution_seconds: 0.1,
                queue_wait_seconds: 0,
                created_at_utc: '2026-12-03T12:00:00Z',
                started_at_utc: '2026-12-03T12:00:00Z',
                updated_at_utc: '2026-12-03T12:00:00Z',
                completed_at_utc: '2026-12-03T12:00:00Z',
                expires_at_utc: null,
                dataset_id: 'ds-12345678',
                resolved_reference_time_utc: '2026-12-03T12:00:00Z',
                summary: SAMPLE_SCREENING.summary,
                diagnostics: null,
                error: null,
              }),
              { status: 200, headers: { 'Content-Type': 'application/json' } },
            ),
          );
        }
        if (url === '/api/collisions/jobs/job-workload-1/result' || url.startsWith('/api/collisions/screen')) {
          if (url.startsWith('/api/collisions/screen')) {
            screenCalls.push(url);
          }
          if (forceWorkload422 && url.includes('coarse_step_seconds=60')) {
            return Promise.resolve(
              new Response(
                JSON.stringify({ detail: 'Coarse pair-interval workload exceeds limit (450000000).' }),
                { status: 422, headers: { 'Content-Type': 'application/json' } },
              ),
            );
          }
          return Promise.resolve(
            new Response(
              JSON.stringify({
                ...SAMPLE_SCREENING,
                summary: {
                  ...SAMPLE_SCREENING.summary,
                  screening_mode: 'all_pairs',
                  total_events_detected: 3,
                  retained_events: 3,
                  returned_events: 3,
                },
                events: [passiveEv1, passiveEv2, maneuverEv],
              }),
              { status: 200, headers: { 'Content-Type': 'application/json' } },
            ),
          );
        }
        if (url.startsWith('/api/risk/assess')) {
          return Promise.resolve(
            new Response(JSON.stringify({ summary: { total_assessed: 0 }, assessments: [] }), {
              status: 200,
              headers: { 'Content-Type': 'application/json' },
            }),
          );
        }
        return Promise.resolve(new Response(JSON.stringify({ detail: 'Optional offline' }), { status: 404 }));
      }),
    );

    renderWithProvider(<ConjunctionsView satellites={[SAMPLE_RECORD]} />);
    fireEvent.click(screen.getByRole('button', { name: 'Parameters' }));
    fireEvent.change(screen.getByLabelText('Screening mode'), { target: { value: 'all_pairs' } });
    fireEvent.click(screen.getByRole('button', { name: 'Run screening' }));

    await waitFor(() => {
      expect(screenCalls.some((u) => u.includes('mode=all_pairs') && u.includes('limit=1000'))).toBe(true);
    });
    await waitFor(() => {
      expect(screen.getAllByRole('button', { name: 'Plan maneuver' }).length).toBeGreaterThanOrEqual(2);
    });
    expect(screen.getByText('1 pair with spacecraft')).toBeInTheDocument();

    // Filtering by With spacecraft (1) isolates the active spacecraft row
    fireEvent.click(screen.getByRole('button', { name: 'With spacecraft (1)' }));
    expect(screen.getAllByText(/STARLINK-1039/).length).toBeGreaterThanOrEqual(2);
    expect(screen.queryByText(/1\.250 km/)).not.toBeInTheDocument();

    // Unfilter, click a debris pair, and verify recovery jump button appears in inspector
    fireEvent.click(screen.getByRole('button', { name: 'With spacecraft (1)' }));
    fireEvent.click(screen.getByText('1.250 km'));
    expect(screen.getByRole('button', { name: 'Passive (debris pair)' })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Jump to spacecraft pair' }));
    expect(screen.getAllByRole('button', { name: 'Plan maneuver' }).length).toBeGreaterThanOrEqual(2);

    // Simulate 422 coarse workload error and verify 120s step recovery
    forceWorkload422 = true;
    fireEvent.click(screen.getByRole('button', { name: 'Run screening' }));
    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Retry with 120 s step' })).toBeInTheDocument();
    });
    expect(screen.getByRole('button', { name: 'Switch to Satellites vs debris' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Retry with 120 s step' }));
    await waitFor(() => {
      expect(screenCalls.some((u) => u.includes('coarse_step_seconds=120'))).toBe(true);
    });
  });
});
