import { expect, it } from 'vitest';
import { suggestions, toUtcIsoOffset } from '@/lib/maneuverSearch';
import type { SearchEvidence } from '@/types/api';

const tca = '2026-12-03T04:00:00+05:30';
const now = Date.parse('2026-12-02T12:00:00Z');
const evidence: SearchEvidence = {
  requested: {
    conjunction_event_id: 'a', target_norad_id: 1, secondary_norad_id: 2,
    burn_window_start_utc: toUtcIsoOffset(tca, 123), burn_window_end_utc: toUtcIsoOffset(tca, 22),
    evaluation_horizon_hours: 1, min_delta_v_m_s: 0.05, max_delta_v_m_s: 2,
    target_separation_km: 10, max_candidates: 8, search_profile: 'default', max_wall_clock_seconds: 25,
  },
  effective_start_utc: toUtcIsoOffset(tca, 123), assessment_end_utc: toUtcIsoOffset(tca, -120),
  dynamics: 'central_plus_j2', demonstration: false, burn_times_tested: 3, candidate_limit: 12,
  omitted_dimensions: ['partial_pure_rtn_axes'], outcomes: { suitable_below_target: 8 },
  freshness: ['fresh', 'fresh'], best_valid_minimum_km: 6,
};

it('converts offset timestamps across UTC midnight and preserves manual offsets', () => {
  expect(toUtcIsoOffset(tca, 540)).toBe('2026-12-02T13:30:00.000Z');
  expect(evidence.effective_start_utc).toBe('2026-12-02T20:27:00.000Z');
  expect(toUtcIsoOffset('bad', 360)).toBe('');
});

it('uses measured coverage and never relaxes operational constraints', () => {
  const changes = suggestions(evidence, tca, 'no_suitable_candidate', now);
  expect(Object.fromEntries(changes.map(c => [c.field, c.value]))).toEqual({
    max_candidates: 12, evaluation_horizon_hours: 3,
    burn_window_start_utc: toUtcIsoOffset(tca, 540), burn_window_end_utc: toUtcIsoOffset(tca, 15),
  });
  expect(changes.every(c => c.reason && c.benefit && c.cost)).toBe(true);
});

it('suppresses advice for stale, expired or incomplete evidence', () => {
  for (const status of ['failed', 'partial_search', 'no_maneuver_needed'])
    expect(suggestions(evidence, tca, status, now)).toEqual([]);
  expect(suggestions({ ...evidence, freshness: ['stale'] }, tca, 'no_suitable_candidate', now)).toEqual([]);
  expect(suggestions(evidence, tca, 'no_suitable_candidate', Date.parse(tca))).toEqual([]);
});
