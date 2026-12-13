import React from 'react';
import { describe, expect, it, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, act, cleanup } from '@testing-library/react';
import { ConjunctionsView } from '@/components/dashboard/ConjunctionsView';
import * as endpoints from '@/api/endpoints';
import type { CollisionJobStatusResponse, CollisionScreenResponse } from '@/types/api';
import { KesslerApiError } from '@/api/client';

const mockSetLatestScreening = vi.fn();
const mockMergeRiskAssessments = vi.fn();
const mockSetDatasetIdentity = vi.fn();
const mockSetConjunctionContext = vi.fn();

vi.mock('@/state/missionControlContext', () => ({
  useMissionControl: () => ({
    satellites: [],
    selectedNoradId: 25544,
    setSelectedNoradId: vi.fn(),
    clockMode: 'fixed_demo',
    realtimeAnchorMs: null,
    backendReferenceTimeMs: Date.parse('2026-12-08T18:42:59Z'),
    latestScreening: null,
    setLatestScreening: mockSetLatestScreening,
    latestRiskByEventId: {},
    mergeRiskAssessments: mockMergeRiskAssessments,
    setDatasetIdentity: mockSetDatasetIdentity,
    conjunctionContext: { eventId: null, primaryNoradId: null, secondaryNoradId: null },
    setConjunctionContext: mockSetConjunctionContext,
  }),
}));

vi.mock('@/api/useOptionalTrajectory', () => ({
  useOptionalTrajectory: () => ({ data: null, loading: false, error: null }),
}));

vi.mock('@/components/globe/CesiumGlobe', () => ({
  CesiumGlobe: () => <div data-testid="cesium-globe-mock" />,
}));

vi.mock('recharts', async () => {
  const actual = await vi.importActual<typeof import('recharts')>('recharts');
  return {
    ...actual,
    ResponsiveContainer: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  };
});

function makeJobStatus(overrides: Partial<CollisionJobStatusResponse> = {}): CollisionJobStatusResponse {
  return {
    job_id: 'job_test_123',
    status: 'running',
    deduplicated: false,
    queue_position: null,
    progress: {
      stage: 'broad_phase',
      completed_units: 5,
      total_units: 10,
      percent: 50,
      indeterminate: false,
      updated_at_utc: '2026-12-08T18:43:00Z',
    },
    elapsed_execution_seconds: 1.5,
    queue_wait_seconds: 0.1,
    created_at_utc: '2026-12-08T18:42:59Z',
    started_at_utc: '2026-12-08T18:42:59Z',
    updated_at_utc: '2026-12-08T18:43:00Z',
    completed_at_utc: null,
    expires_at_utc: null,
    dataset_id: 'ds_test',
    resolved_reference_time_utc: '2026-12-08T18:42:59Z',
    summary: null,
    diagnostics: null,
    error: null,
    ...overrides,
  };
}

function makeScreenResult(): CollisionScreenResponse {
  return {
    summary: {
      screening_id: 'scr_test_1',
      dataset_id: 'ds_test',
      screening_mode: 'satellites_vs_debris',
      start_time_utc: '2026-12-08T18:42:59Z',
      end_time_utc: '2026-12-09T18:42:59Z',
      generated_at_utc: '2026-12-08T18:43:05Z',
      evaluation_reference_time_utc: '2026-12-08T18:42:59Z',
      horizon_hours: 24,
      coarse_step_seconds: 60,
      threshold_km: 25,
      target_norad_id: null,
      category_filter: null,
      result_limit: 250,
      available_objects: 592,
      selected_objects: 592,
      filtered_out_objects: 0,
      eligible_pairs: 1000,
      fully_screened_pairs: 1000,
      partially_screened_pairs: 0,
      unprocessed_pairs: 0,
      skipped_pairs: 0,
      failed_objects: 0,
      failed_propagation_samples: 0,
      candidate_intervals: 12,
      subdivided_intervals: 0,
      unresolved_intervals: 0,
      unexamined_intervals: 0,
      refinement_failures: 0,
      total_events_detected: 0,
      retained_events: 0,
      returned_events: 0,
      is_truncated: false,
      is_count_incomplete: false,
      served_from_cache: false,
      computation_time_ms: 120,
      coordinate_frame: 'TEME',
      propagation_model: 'SGP4',
      data_source_status: 'live',
      freshness: 'fresh',
      offline_mode: false,
      reference_time_mode: 'explicit',
      completeness: 'complete',
      warnings: [],
    },
    events: [],
  };
}

describe('ConjunctionsView background job workflow', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    vi.clearAllMocks();
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('submits a background job, polls progress, and fetches the completed result', async () => {
    vi.spyOn(endpoints, 'submitCollisionJob').mockResolvedValueOnce(
      makeJobStatus({ status: 'queued', queue_position: 1, progress: { stage: 'queued', completed_units: null, total_units: null, percent: 0, indeterminate: true, updated_at_utc: '2026-12-08T18:42:59Z' } }),
    );
    vi.spyOn(endpoints, 'fetchCollisionJobStatus')
      .mockResolvedValueOnce(makeJobStatus({ status: 'running' }))
      .mockResolvedValueOnce(makeJobStatus({ status: 'completed', completed_at_utc: '2026-12-08T18:43:05Z' }));
    const resultSpy = vi.spyOn(endpoints, 'fetchCollisionJobResult').mockResolvedValueOnce(makeScreenResult());

    render(<ConjunctionsView />);
    fireEvent.click(screen.getByRole('button', { name: /run screening/i }));

    await waitFor(() => {
      expect(screen.getByText(/broad-phase spatial screening/i)).toBeInTheDocument();
    });

    await waitFor(
      () => {
        expect(resultSpy).toHaveBeenCalledWith('job_test_123', expect.any(AbortSignal));
        expect(mockSetLatestScreening).toHaveBeenCalledTimes(1);
      },
      { timeout: 4000 },
    );
  });

  it('retrieves incomplete coverage without treating a failed assessment as a replacement', async () => {
    vi.spyOn(endpoints, 'submitCollisionJob').mockResolvedValueOnce(makeJobStatus({ status: 'incomplete' }));
    const result = makeScreenResult();
    result.summary.completeness = 'failed';
    result.summary.fully_screened_pairs = 0;
    vi.spyOn(endpoints, 'fetchCollisionJobResult').mockResolvedValueOnce(result);
    render(<ConjunctionsView />);
    fireEvent.click(screen.getAllByRole('button', { name: /run screening/i })[0]!);
    expect(await screen.findByText(/no assessment is available/i)).toBeInTheDocument();
    expect(mockSetLatestScreening).not.toHaveBeenCalled();
  });

  it('cancels an active screening job cleanly', async () => {
    vi.spyOn(endpoints, 'submitCollisionJob').mockResolvedValueOnce(makeJobStatus({ status: 'running' }));
    vi.spyOn(endpoints, 'fetchCollisionJobStatus').mockResolvedValue(makeJobStatus({ status: 'running' }));
    const cancelSpy = vi
      .spyOn(endpoints, 'cancelCollisionJob')
      .mockResolvedValueOnce(makeJobStatus({ status: 'cancelled' }));

    render(<ConjunctionsView />);
    fireEvent.click(screen.getAllByRole('button', { name: /run screening/i })[0]!);

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /^cancel$/i })).toBeInTheDocument();
    });

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /^cancel$/i }));
    });

    expect(cancelSpy).toHaveBeenCalledWith('job_test_123');
    await waitFor(() => {
      expect(screen.getByText(/screening job was cancelled/i)).toBeInTheDocument();
    });
  });

  it('recovers an active job from sessionStorage and handles 410 expiration', async () => {
    window.sessionStorage.setItem(
      'kessler.active_collision_job_v1',
      JSON.stringify({ jobId: 'job_expired_999', mode: 'satellites_vs_debris', coarseStepSeconds: 60 }),
    );
    vi.spyOn(endpoints, 'fetchCollisionJobStatus').mockRejectedValueOnce(
      new KesslerApiError({ status: 410, message: 'Job expired' }),
    );

    render(<ConjunctionsView />);

    await waitFor(() => {
      expect(screen.getByText(/expired or is no longer available/i)).toBeInTheDocument();
    });
    expect(window.sessionStorage.getItem('kessler.active_collision_job_v1')).toBeNull();
  });

  it('fetches result via real apiFetchJson/fetch without aborting signal on completed poll', async () => {
    const resultCalls: Array<{ url: string; aborted: boolean }> = [];
    const riskCalls: string[] = [];

    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const signal = init?.signal;
        if (signal?.aborted) {
          return Promise.reject(new DOMException('The operation was aborted.', 'AbortError'));
        }
        if (url.endsWith('/api/collisions/jobs')) {
          return Promise.resolve(
            new Response(JSON.stringify(makeJobStatus({ status: 'running' })), {
              status: 202,
              headers: { 'Content-Type': 'application/json' },
            }),
          );
        }
        if (url.endsWith('/api/collisions/jobs/job_test_123')) {
          return Promise.resolve(
            new Response(
              JSON.stringify(makeJobStatus({ status: 'completed', progress: { stage: 'completed', completed_units: 10, total_units: 10, percent: 100, indeterminate: false, updated_at_utc: '2026-12-08T18:43:05Z' } })),
              { status: 200, headers: { 'Content-Type': 'application/json' } },
            ),
          );
        }
        if (url.endsWith('/api/collisions/jobs/job_test_123/result')) {
          resultCalls.push({ url, aborted: Boolean(signal?.aborted) });
          return Promise.resolve(
            new Response(JSON.stringify(makeScreenResult()), {
              status: 200,
              headers: { 'Content-Type': 'application/json' },
            }),
          );
        }
        if (url.endsWith('/api/risk/assess')) {
          riskCalls.push(url);
          return Promise.resolve(
            new Response(JSON.stringify({ summary: { total_assessed: 0 }, assessments: [] }), {
              status: 200,
              headers: { 'Content-Type': 'application/json' },
            }),
          );
        }
        return Promise.resolve(new Response(JSON.stringify({ detail: 'Not found' }), { status: 404 }));
      }),
    );

    render(<ConjunctionsView />);
    fireEvent.click(screen.getAllByRole('button', { name: /run screening/i })[0]!);

    await waitFor(
      () => {
        expect(resultCalls.length).toBe(1);
        expect(resultCalls[0]!.aborted).toBe(false);
        expect(mockSetLatestScreening).toHaveBeenCalledTimes(1);
        expect(screen.getAllByRole('button', { name: /run screening/i })[0]).not.toBeDisabled();
        expect(screen.queryByRole('button', { name: /^cancel$/i })).not.toBeInTheDocument();
        expect(window.sessionStorage.getItem('kessler.active_collision_job_v1')).toBeNull();
      },
      { timeout: 4000 },
    );
  });

  it('handles uppercase backend status, StrictMode, session header, and partial risk failure with retry', async () => {
    const seenHeaders: Array<string | null> = [];
    let riskAttempt = 0;

    const eventFixture: CollisionScreenResponse['events'][number] = {
      event_id: 'ev_partial_1',
      dataset_id: 'ds_test',
      object_a: {
        norad_cat_id: 25544,
        object_name: 'ISS (ZARYA)',
        category: 'iss',
        orbital_epoch_utc: '2026-12-08T12:00:00Z',
        retrieved_at_utc: '2026-12-08T18:00:00Z',
        orbital_element_age_at_tca_seconds: 43200,
        data_source_status: 'live',
        freshness: 'fresh',
        position_gcrs_km: { x_km: 6778, y_km: 0, z_km: 0 },
        velocity_gcrs_km_s: { vx_km_s: 0, vy_km_s: 7.66, vz_km_s: 0, speed_km_s: 7.66 },
      },
      object_b: {
        norad_cat_id: 34567,
        object_name: 'COSMOS 2251 DEB',
        category: 'debris',
        orbital_epoch_utc: '2026-12-01T12:00:00Z',
        retrieved_at_utc: '2026-12-08T18:00:00Z',
        orbital_element_age_at_tca_seconds: 648000,
        data_source_status: 'live',
        freshness: 'stale',
        position_gcrs_km: { x_km: 6779, y_km: 0, z_km: 0 },
        velocity_gcrs_km_s: { vx_km_s: 0, vy_km_s: -7.66, vz_km_s: 0, speed_km_s: 7.66 },
      },
      tca_utc: '2026-12-09T00:00:00Z',
      time_until_tca_seconds: 18000,
      has_passed: false,
      minimum_separation_km: 1.0,
      relative_speed_km_s: 14.5,
      relative_position_gcrs_km: { x_km: 1, y_km: 0, z_km: 0 },
      relative_velocity_gcrs_km_s: { vx_km_s: 0, vy_km_s: -14.5, vz_km_s: 0, speed_km_s: 14.5 },
      achieved_tolerance_seconds: 0.005,
      is_boundary_constrained: false,
      refinement_status: 'converged',
      warnings: [],
    };

    const partialResult: CollisionScreenResponse = {
      ...makeScreenResult(),
      summary: {
        ...makeScreenResult().summary,
        completeness: 'partial',
        is_truncated: true,
        total_events_detected: 3255,
        returned_events: 1,
        warnings: ['Candidate interval budget (300000) reached; screening is partial.'],
      },
      events: [eventFixture],
    };

    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const headers = init?.headers as Record<string, string> | undefined;
        if (headers && 'X-Kessler-Session-Id' in headers) {
          seenHeaders.push(headers['X-Kessler-Session-Id'] ?? null);
        }
        if (url.endsWith('/api/collisions/jobs')) {
          return Promise.resolve(
            new Response(
              JSON.stringify(makeJobStatus({ status: 'RUNNING' as CollisionJobStatusResponse['status'] })),
              { status: 202, headers: { 'Content-Type': 'application/json' } },
            ),
          );
        }
        if (url.endsWith('/api/collisions/jobs/job_test_123')) {
          return Promise.resolve(
            new Response(
              JSON.stringify(makeJobStatus({ status: 'COMPLETED' as CollisionJobStatusResponse['status'] })),
              { status: 200, headers: { 'Content-Type': 'application/json' } },
            ),
          );
        }
        if (url.endsWith('/api/collisions/jobs/job_test_123/result')) {
          return Promise.resolve(
            new Response(JSON.stringify(partialResult), {
              status: 200,
              headers: { 'Content-Type': 'application/json' },
            }),
          );
        }
        if (url.endsWith('/api/risk/assess')) {
          riskAttempt += 1;
          if (riskAttempt === 1) {
            return Promise.resolve(new Response(JSON.stringify({ detail: 'Risk service busy' }), { status: 503 }));
          }
          return Promise.resolve(
            new Response(JSON.stringify({ summary: { total_assessed: 1 }, assessments: [] }), {
              status: 200,
              headers: { 'Content-Type': 'application/json' },
            }),
          );
        }
        return Promise.resolve(new Response(JSON.stringify({ detail: 'Not found' }), { status: 404 }));
      }),
    );

    render(
      <React.StrictMode>
        <ConjunctionsView />
      </React.StrictMode>,
    );
    fireEvent.click(screen.getAllByRole('button', { name: /run screening/i })[0]!);

    await waitFor(
      () => {
        expect(mockSetLatestScreening).toHaveBeenCalledWith(partialResult);
        expect(screen.getByText(/risk assessment could not score 1 of 1 events/i)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: /retry risk assessment/i })).toBeInTheDocument();
      },
      { timeout: 4000 },
    );

    expect(seenHeaders.length).toBeGreaterThanOrEqual(3);
    expect(seenHeaders.every((h) => typeof h === 'string' && h.length > 0)).toBe(true);
  });

  it('surfaces result retrieval failure with actionable retry without losing state', async () => {
    let resultCalls = 0;
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith('/api/collisions/jobs')) {
          return Promise.resolve(
            new Response(JSON.stringify(makeJobStatus({ status: 'completed' })), {
              status: 200,
              headers: { 'Content-Type': 'application/json' },
            }),
          );
        }
        if (url.endsWith('/api/collisions/jobs/job_test_123/result')) {
          resultCalls += 1;
          if (resultCalls === 1) {
            return Promise.resolve(new Response(JSON.stringify({ detail: 'Temporary gateway error' }), { status: 502 }));
          }
          return Promise.resolve(
            new Response(JSON.stringify(makeScreenResult()), {
              status: 200,
              headers: { 'Content-Type': 'application/json' },
            }),
          );
        }
        return Promise.resolve(new Response(JSON.stringify({ detail: 'Not found' }), { status: 404 }));
      }),
    );

    render(<ConjunctionsView />);
    fireEvent.click(screen.getAllByRole('button', { name: /run screening/i })[0]!);

    await waitFor(() => {
      expect(screen.getByText(/result retrieval failed/i)).toBeInTheDocument();
      expect(screen.getByRole('button', { name: /retry result retrieval/i })).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: /retry result retrieval/i }));

    await waitFor(() => {
      expect(resultCalls).toBe(2);
      expect(mockSetLatestScreening).toHaveBeenCalledTimes(1);
    });
  });

  it('enables 168 h (7 d) horizon preset when capabilities report bg_max_horizon_hours=168', async () => {
    const submittedBodies: Array<{ horizon_hours?: number }> = [];
    let capCalls = 0;
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith('/api/collisions/capabilities')) {
          capCalls += 1;
          return Promise.resolve(
            new Response(
              JSON.stringify({
                sync_max_horizon_hours: 72,
                bg_max_horizon_hours: 168,
                max_objects: 2000,
                max_pairs: 1999000,
                max_coarse_pair_intervals: 10100000000,
                max_candidate_intervals: 750000,
                max_refinement_evals: 6000000,
                max_limit: 1000,
                supported_steps_seconds: [30, 60, 120],
              }),
              { status: 200, headers: { 'Content-Type': 'application/json' } },
            ),
          );
        }
        if (url.endsWith('/api/collisions/jobs')) {
          submittedBodies.push(JSON.parse(String(init?.body ?? '{}')) as { horizon_hours?: number });
          return Promise.resolve(
            new Response(JSON.stringify(makeJobStatus({ status: 'completed' })), {
              status: 200,
              headers: { 'Content-Type': 'application/json' },
            }),
          );
        }
        if (url.endsWith('/api/collisions/jobs/job_test_123/result')) {
          return Promise.resolve(
            new Response(JSON.stringify(makeScreenResult()), {
              status: 200,
              headers: { 'Content-Type': 'application/json' },
            }),
          );
        }
        return Promise.resolve(new Response(JSON.stringify({ detail: 'Not found' }), { status: 404 }));
      }),
    );

    render(<ConjunctionsView />);
    fireEvent.click(screen.getAllByRole('button', { name: 'Parameters' })[0]!);

    await waitFor(
      () => {
        expect(capCalls).toBeGreaterThanOrEqual(1);
        expect(screen.getByLabelText(/horizon \(hours/i)).toHaveAttribute('max', '168');
        expect(screen.getByRole('button', { name: '168 h (7 d)' })).toBeInTheDocument();
      },
      { timeout: 3000 },
    );

    fireEvent.click(screen.getByRole('button', { name: '168 h (7 d)' }));
    expect(screen.getByText(/extended 7-day horizon \(168 h\)/i)).toBeInTheDocument();

    fireEvent.click(screen.getAllByRole('button', { name: /run screening/i })[0]!);
    await waitFor(() => {
      expect(submittedBodies.length).toBe(1);
      expect(submittedBodies[0]!.horizon_hours).toBe(168);
    });
  });

  it('displays incomplete-coverage warning when partial screening returns 0 events', async () => {
    const partialEmpty: CollisionScreenResponse = {
      ...makeScreenResult(),
      summary: {
        ...makeScreenResult().summary,
        completeness: 'partial',
        eligible_pairs: 750999,
        fully_screened_pairs: 120000,
        total_events_detected: 0,
        returned_events: 0,
        warnings: ['Candidate interval budget (750000) reached; screening is partial.'],
      },
      events: [],
    };
    const origUseMissionControl = (await import('@/state/missionControlContext')).useMissionControl;
    vi.spyOn(await import('@/state/missionControlContext'), 'useMissionControl').mockReturnValue({
      ...origUseMissionControl(),
      latestScreening: partialEmpty,
    });

    render(<ConjunctionsView />);
    expect(screen.getByText(/screening returned 0 verified events with partial coverage/i)).toBeInTheDocument();
    expect(screen.queryByText(/no predicted close approaches below/i)).not.toBeInTheDocument();
  });
});
