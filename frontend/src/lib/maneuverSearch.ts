import type { SearchEvidence } from '@/types/api';

export const presets = [[90, 20], [75, 15], [120, 30], [360, 30], [540, 30]] as const;

export function toUtcIsoOffset(tcaIso: string, minutesBefore: number) {
  const ms = Date.parse(tcaIso);
  return Number.isFinite(ms) ? new Date(ms - minutesBefore * 60_000).toISOString() : '';
}

export type Change = {
  field: 'max_candidates' | 'burn_window_start_utc' | 'burn_window_end_utc' | 'evaluation_horizon_hours';
  label: string;
  value: number | string;
  reason: string;
  benefit: string;
  cost: string;
};

export function suggestions(e: SearchEvidence, tca: string, status: string, now: number): Change[] {
  const r = e.requested;
  const changes: Change[] = [];
  if (status !== 'no_suitable_candidate' || e.freshness.some(f => f !== 'fresh')) return changes;
  const start = Date.parse(e.effective_start_utc);
  const end = Date.parse(r.burn_window_end_utc);
  const encounter = Date.parse(tca);
  const floor = e.demonstration ? start : Math.max(start, now + (r.lead_time_seconds ?? 0) * 1000);
  if (floor > end || !e.burn_times_tested) return changes;
  const hours = Math.ceil((Date.parse(e.assessment_end_utc) - end) / 3600000);
  if (Date.parse(e.assessment_end_utc) > end + r.evaluation_horizon_hours * 3600000 + 1 && hours <= 72 &&
      end - start + hours * 3600000 <= 72 * 3600000) {
    changes.push({ field: 'evaluation_horizon_hours', label: 'Horizon (h)', value: hours,
      reason: 'The solver extended the requested interval through post-TCA observation.',
      benefit: 'Include that interval explicitly in the request.', cost: 'Rounding up can add propagation work.' });
  }
  if (!e.outcomes.suitable_below_target && !e.omitted_dimensions.length) return changes;
  const limit = Math.min(e.candidate_limit, 120);
  if (Object.values(e.outcomes).reduce((sum, n) => sum + n, 0) >= r.max_candidates &&
      r.max_candidates < limit && (e.omitted_dimensions.length || e.burn_times_tested < 9)) {
    changes.push({ field: 'max_candidates', label: 'Candidate budget', value: Math.min(limit, r.max_candidates + 8),
      reason: e.omitted_dimensions.join(', ') || 'Only ' + e.burn_times_tested + ' burn times sampled.',
      benefit: 'Test more RTN and magnitude combinations within existing bounds.',
      cost: 'More CPU time. The wall-clock limit still applies.' });
  }
  if (e.outcomes.suitable_below_target) {
    const earlier = Math.max(e.demonstration ? start : now + 60000 + (r.lead_time_seconds ?? 0) * 1000, encounter - 540 * 60000);
    if (earlier < start - 60000 && Date.parse(e.assessment_end_utc) - earlier <= 72 * 3600000)
      changes.push({ field: 'burn_window_start_utc', label: 'Start (UTC)', value: new Date(earlier).toISOString(),
        reason: 'Validated burns fell short of the target.', benefit: 'Test longer drift times for the same impulse.',
        cost: 'Longer propagation can increase model disagreement. Verify scheduling authority.' });
    if (end < encounter - 15 * 60000 && encounter - 15 * 60000 - start + r.evaluation_horizon_hours * 3600000 <= 72 * 3600000)
      changes.push({ field: 'burn_window_end_utc', label: 'End (UTC)', value: toUtcIsoOffset(tca, 15),
        reason: 'Later phases were excluded.', benefit: 'Explore different encounter geometry.',
        cost: 'Less time for displacement. Verify command lead time and mission limits.' });
  }
  return changes;
}
