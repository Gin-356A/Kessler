import { act, renderHook } from '@testing-library/react';
import type { ReactNode } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { KesslerApiError, apiFetchJson } from '@/api/client';
import { fetchOrbitPositions } from '@/api/endpoints';
import { MissionControlProvider, useMissionControl } from '@/state/missionControlContext';

describe('API client and mission control state', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('builds orbit positions query params and maps validated response', async () => {
    const payload = {
      calculation_timestamp_utc: '2026-11-28T06:30:00Z',
      coordinate_frame: 'GCRS',
      geographic_datum: 'WGS84',
      propagation_model: 'SGP4 (Skyfield)',
      total_available: 600,
      selected_count: 100,
      successful_count: 100,
      failed_count: 0,
      positions: [],
      cache_status: 'fresh',
      data_source_status: 'persisted',
      offline_mode: true,
      reference_time_mode: 'demonstration',
      warnings: [],
      propagation_failures: [],
    };
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(payload), { status: 200, headers: { 'Content-Type': 'application/json' } }),
    );
    vi.stubGlobal('fetch', fetchMock);

    const res = await fetchOrbitPositions({ category: 'iss', limit: 100, at: '2026-11-28T06:30:00Z' });
    expect(res.total_available).toBe(600);
    expect(res.offline_mode).toBe(true);
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/orbits/positions?category=iss&limit=100&at=2026-11-28T06%3A30%3A00Z',
      expect.objectContaining({ method: 'GET' }),
    );
  });

  it('surfaces HTTP validation errors and malformed JSON as KesslerApiError', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: 'Invalid timestamp' }), { status: 422 })),
    );
    await expect(apiFetchJson('/api/orbits/positions')).rejects.toMatchObject({
      name: 'KesslerApiError',
      status: 422,
      isValidationError: true,
      detail: 'Invalid timestamp',
    });

    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('not-json', { status: 200 })));
    await expect(apiFetchJson('/api/satellites/summary')).rejects.toBeInstanceOf(KesslerApiError);
  });

  it('enforces fixed demonstration reference time and category/selection transitions', () => {
    const wrapper = ({ children }: { children: ReactNode }) => (
      <MissionControlProvider>{children}</MissionControlProvider>
    );
    const { result } = renderHook(() => useMissionControl(), { wrapper });

    act(() => {
      result.current.syncBackendReferenceTime('2026-11-28T06:30:00Z', 'demonstration', true);
    });
    expect(result.current.clockMode).toBe('demonstration');
    expect(result.current.simulationTimeMs).toBe(Date.parse('2026-11-28T06:30:00Z'));

    act(() => {
      result.current.toggleCategory('debris');
      result.current.selectSatellite(null);
    });
    expect(result.current.categoryVisibility.debris).toBe(false);
    expect(result.current.selectedNoradId).toBeNull();
    expect(result.current.trackSelected).toBe(false);
  });
});
