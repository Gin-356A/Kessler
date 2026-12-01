import { useEffect, useMemo } from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import {
  useAiStatusQuery,
  useHealthQuery,
  useOrbitPositionsQuery,
  useOrbitTrajectoryQuery,
  useSatelliteSummaryQuery,
  useSatellitesQuery,
  useSingleOrbitPositionQuery,
} from '@/api/queries';
import { CatalogSidebar } from '@/components/dashboard/CatalogSidebar';
import { ClockControlsBar } from '@/components/dashboard/ClockControlsBar';
import { Step7BPlaceholderView } from '@/components/dashboard/Step7BPlaceholderView';
import { TelemetrySidebar } from '@/components/dashboard/TelemetrySidebar';
import { CesiumGlobe } from '@/components/globe/CesiumGlobe';
import { TopNavBar } from '@/components/layout/TopNavBar';
import { frontendEnv } from '@/lib/env';
import { isValidTimestampMs } from '@/lib/coordinates';
import { MissionControlProvider, useMissionControl } from '@/state/missionControlContext';
import type { OrbitalPosition, SatelliteRecord } from '@/types/api';

const getErrorMessage = (err: unknown): string | null => {
  if (!err) return null;
  if (err instanceof Error) return err.message;
  if (typeof err === 'string') return err;
  return 'Request failed';
};

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      staleTime: 15000,
    },
  },
});

function DashboardShell() {
  const {
    activeTab,
    selectedNoradId,
    clockMode,
    syncBackendReferenceTime,
    setPlaybackWindow,
    backendReferenceTimeMs,
  } = useMissionControl();

  const healthQ = useHealthQuery();
  const summaryQ = useSatelliteSummaryQuery();
  const satellitesQ = useSatellitesQuery();
  const aiStatusQ = useAiStatusQuery();

  const offlineMode = Boolean(summaryQ.data?.offline_mode);
  const positionsAtParam =
    clockMode === 'demonstration' && backendReferenceTimeMs !== null
      ? new Date(backendReferenceTimeMs).toISOString()
      : null;

  const positionsQ = useOrbitPositionsQuery({
    limit: frontendEnv.defaultPositionsLimit,
    at: positionsAtParam,
    realtimePoll: clockMode === 'realtime' && !offlineMode,
  });

  const singlePosQ = useSingleOrbitPositionQuery(selectedNoradId, positionsAtParam);
  const trajectoryQ = useOrbitTrajectoryQuery({
    noradId: selectedNoradId,
    startTime: positionsAtParam,
    durationHours: frontendEnv.defaultTrajectoryHours,
    stepSeconds: frontendEnv.defaultTrajectoryStepSeconds,
    enabled: selectedNoradId !== null,
  });

  useEffect(() => {
    if (positionsQ.data) {
      syncBackendReferenceTime(
        positionsQ.data.calculation_timestamp_utc,
        positionsQ.data.reference_time_mode,
        positionsQ.data.offline_mode,
      );
    }
  }, [positionsQ.data, syncBackendReferenceTime]);

  useEffect(() => {
    const traj = trajectoryQ.data;
    if (!traj || traj.norad_cat_id !== selectedNoradId || traj.trajectory.length < 2) {
      setPlaybackWindow(null);
      return;
    }
    const startMs = isValidTimestampMs(traj.start_time_utc);
    const endMs = isValidTimestampMs(traj.end_time_utc);
    if (startMs !== null && endMs !== null && endMs > startMs) {
      setPlaybackWindow({ startMs, endMs, noradId: traj.norad_cat_id });
    } else {
      setPlaybackWindow(null);
    }
  }, [trajectoryQ.data, selectedNoradId, setPlaybackWindow]);

  const satellites = satellitesQ.data?.satellites ?? [];
  const positions = positionsQ.data?.positions ?? [];

  const satellitesByNorad = useMemo(() => {
    const map = new Map<number, SatelliteRecord>();
    for (const s of satellites) map.set(s.norad_cat_id, s);
    return map;
  }, [satellites]);

  const positionsByNorad = useMemo(() => {
    const map = new Map<number, OrbitalPosition>();
    for (const p of positions) map.set(p.norad_cat_id, p);
    return map;
  }, [positions]);

  const selectedRecord = selectedNoradId !== null ? satellitesByNorad.get(selectedNoradId) : undefined;
  const selectedBatchPos = selectedNoradId !== null ? positionsByNorad.get(selectedNoradId) : undefined;

  const dataSourceStatus =
    positionsQ.data?.data_source_status ?? summaryQ.data?.data_source_status ?? 'unavailable';
  const freshness = positionsQ.data?.cache_status ?? satellitesQ.data?.cache_status ?? 'unknown';

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#050914] text-slate-100">
      <TopNavBar
        health={healthQ.data}
        healthError={healthQ.isError}
        isFetchingHealth={healthQ.isFetching}
        offlineMode={offlineMode}
        dataSourceStatus={dataSourceStatus}
        freshness={freshness}
        aiStatus={aiStatusQ.data}
      />

      {activeTab === 'overview' ? (
        <>
          <main className="flex flex-1 flex-col md:flex-row min-h-0 overflow-hidden">
            <CatalogSidebar
              summary={summaryQ.data}
              satellites={satellites}
              positionsByNorad={positionsByNorad}
              selectedLimitCount={positionsQ.data?.selected_count ?? 0}
              totalAvailableForPropagation={positionsQ.data?.total_available ?? summaryQ.data?.total_tracked ?? 0}
              successfulPropagationCount={positionsQ.data?.successful_count ?? 0}
              failedPropagationCount={positionsQ.data?.failed_count ?? 0}
              isLoading={satellitesQ.isLoading}
              hasError={satellitesQ.isError}
            />

            <CesiumGlobe positions={positions} trajectory={trajectoryQ.data} />

            <TelemetrySidebar
              selectedRecord={selectedRecord}
              batchPosition={selectedBatchPos}
              singlePosition={singlePosQ.data}
              singlePositionError={getErrorMessage(singlePosQ.error)}
              trajectory={trajectoryQ.data}
              trajectoryLoading={trajectoryQ.isLoading}
              trajectoryError={getErrorMessage(trajectoryQ.error)}
            />
          </main>
          <ClockControlsBar offlineMode={offlineMode} />
        </>
      ) : (
        <Step7BPlaceholderView tab={activeTab} />
      )}
    </div>
  );
}

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <MissionControlProvider>
        <DashboardShell />
      </MissionControlProvider>
    </QueryClientProvider>
  );
}

export default App;
