const parsePositiveInt = (raw: string | undefined, fallback: number, max: number): number => {
  if (!raw) return fallback;
  const parsed = Number.parseInt(raw, 10);
  if (!Number.isFinite(parsed) || parsed <= 0) return fallback;
  return Math.min(parsed, max);
};

export const frontendEnv = {
  apiBaseUrl: (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/+$/, ''),
  defaultPositionsLimit: parsePositiveInt(import.meta.env.VITE_DEFAULT_POSITIONS_LIMIT, 1000, 2000),
  defaultTrajectoryHours: parsePositiveInt(import.meta.env.VITE_DEFAULT_TRAJECTORY_HOURS, 4, 72),
  defaultTrajectoryStepSeconds: parsePositiveInt(import.meta.env.VITE_DEFAULT_TRAJECTORY_STEP_SECONDS, 60, 3600),
} as const;
