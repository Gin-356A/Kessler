import { useEffect, useState } from 'react';
import { fetchOrbitTrajectory } from '@/api/endpoints';
import type { OrbitPredictionResponse } from '@/types/api';

/**
 * Fetches an SGP4 trajectory for a target NORAD ID cleanly with AbortController cleanup
 * and zero runtime dependency on external query client context.
 */
export function useOptionalTrajectory(params: {
  noradId: number | null;
  startTime: string | null;
  durationHours: number;
  stepSeconds?: number;
  enabled?: boolean;
}): OrbitPredictionResponse | undefined {
  const [data, setData] = useState<OrbitPredictionResponse | undefined>(undefined);
  const enabled = Boolean(params.enabled && params.noradId !== null);
  const stepSeconds = params.stepSeconds ?? 60;

  useEffect(() => {
    if (!enabled || params.noradId === null) {
      setData(undefined);
      return undefined;
    }
    const controller = new AbortController();
    fetchOrbitTrajectory(
      {
        noradId: params.noradId,
        startTime: params.startTime,
        durationHours: params.durationHours,
        stepSeconds,
      },
      controller.signal,
    )
      .then((res) => {
        if (!controller.signal.aborted) setData(res);
      })
      .catch(() => {
        if (!controller.signal.aborted) setData(undefined);
      });

    return () => controller.abort();
  }, [enabled, params.noradId, params.startTime, params.durationHours, stepSeconds]);

  return data;
}
