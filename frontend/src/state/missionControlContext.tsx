import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import type {
  ConjunctionSelectionContext,
  FlightDirectorContext,
  ManeuverContextLink,
  SatelliteCategory,
} from '@/types/api';

export type DashboardTab = 'overview' | 'conjunctions' | 'maneuvers' | 'flight-director' | 'reports';

export type SimulationClockMode = 'realtime' | 'demonstration' | 'playback';

export type PlaybackSpeed = 1 | 10 | 60 | 300;

export interface PlaybackWindow {
  startMs: number;
  endMs: number;
  noradId: number;
}

export interface CategoryVisibility {
  iss: boolean;
  starlink: boolean;
  debris: boolean;
}

interface MissionControlContextValue {
  activeTab: DashboardTab;
  setActiveTab: (tab: DashboardTab) => void;
  selectedNoradId: number | null;
  selectSatellite: (noradId: number | null) => void;
  searchQuery: string;
  setSearchQuery: (q: string) => void;
  categoryVisibility: CategoryVisibility;
  toggleCategory: (cat: SatelliteCategory) => void;
  showLabels: boolean;
  setShowLabels: (v: boolean) => void;
  showTrajectory: boolean;
  setShowTrajectory: (v: boolean) => void;
  trackSelected: boolean;
  setTrackSelected: (v: boolean) => void;
  cameraResetCounter: number;
  triggerCameraReset: () => void;
  clockMode: SimulationClockMode;
  setClockMode: (mode: SimulationClockMode) => void;
  backendReferenceTimeMs: number | null;
  backendReferenceMode: string | null;
  syncBackendReferenceTime: (iso: string | null, refMode: string | null, offlineMode: boolean) => void;
  simulationTimeMs: number;
  seekSimulationTime: (ms: number) => void;
  isPlaying: boolean;
  setIsPlaying: (v: boolean) => void;
  playbackSpeed: PlaybackSpeed;
  setPlaybackSpeed: (speed: PlaybackSpeed) => void;
  playbackWindow: PlaybackWindow | null;
  setPlaybackWindow: (win: PlaybackWindow | null) => void;
  resetClock: () => void;
  leftPanelOpen: boolean;
  setLeftPanelOpen: (v: boolean) => void;
  rightPanelOpen: boolean;
  setRightPanelOpen: (v: boolean) => void;
  datasetIdentity: string | null;
  setDatasetIdentity: (id: string | null) => void;
  conjunctionContext: ConjunctionSelectionContext;
  setConjunctionContext: (ctx: ConjunctionSelectionContext) => void;
  maneuverLink: ManeuverContextLink;
  setManeuverLink: (link: ManeuverContextLink) => void;
  flightDirectorContext: FlightDirectorContext;
  setFlightDirectorContext: (ctx: FlightDirectorContext) => void;
}

const MissionControlContext = createContext<MissionControlContextValue | null>(null);

export function MissionControlProvider({ children }: { children: React.ReactNode }) {
  const [activeTab, setActiveTab] = useState<DashboardTab>('overview');
  const [selectedNoradId, setSelectedNoradId] = useState<number | null>(25544);
  const [searchQuery, setSearchQuery] = useState('');
  const [categoryVisibility, setCategoryVisibility] = useState<CategoryVisibility>({
    iss: true,
    starlink: true,
    debris: true,
  });
  const [showLabels, setShowLabels] = useState(true);
  const [showTrajectory, setShowTrajectory] = useState(true);
  const [trackSelected, setTrackSelected] = useState(false);
  const [cameraResetCounter, setCameraResetCounter] = useState(0);

  const [clockMode, setClockModeState] = useState<SimulationClockMode>('realtime');
  const [backendReferenceTimeMs, setBackendReferenceTimeMs] = useState<number | null>(null);
  const [backendReferenceMode, setBackendReferenceMode] = useState<string | null>(null);
  const [simulationTimeMs, setSimulationTimeMs] = useState<number>(() => Date.now());
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState<PlaybackSpeed>(60);
  const [playbackWindow, setPlaybackWindow] = useState<PlaybackWindow | null>(null);

  const [leftPanelOpen, setLeftPanelOpen] = useState(true);
  const [rightPanelOpen, setRightPanelOpen] = useState(true);

  const [datasetIdentity, setDatasetIdentity] = useState<string | null>(null);
  const [conjunctionContext, setConjunctionContext] = useState<ConjunctionSelectionContext>({
    eventId: null,
    primaryNoradId: null,
    secondaryNoradId: null,
    tcaUtc: null,
    datasetId: null,
  });
  const [maneuverLink, setManeuverLink] = useState<ManeuverContextLink>({
    resultId: null,
    conjunctionEventId: null,
    datasetId: null,
  });
  const [flightDirectorContext, setFlightDirectorContext] = useState<FlightDirectorContext>({
    sessionId: null,
    contextVersion: null,
  });

  const selectSatellite = useCallback((noradId: number | null) => {
    setSelectedNoradId(noradId);
    if (noradId === null) {
      setTrackSelected(false);
      setIsPlaying(false);
    }
  }, []);

  const toggleCategory = useCallback((cat: SatelliteCategory) => {
    setCategoryVisibility((prev) => ({ ...prev, [cat]: !prev[cat] }));
  }, []);

  const triggerCameraReset = useCallback(() => {
    setTrackSelected(false);
    setCameraResetCounter((c) => c + 1);
  }, []);

  const syncBackendReferenceTime = useCallback(
    (iso: string | null, refMode: string | null, offlineMode: boolean) => {
      const parsed = iso ? Date.parse(iso) : NaN;
      if (Number.isFinite(parsed)) {
        setBackendReferenceTimeMs(parsed);
        if (offlineMode || refMode === 'demonstration') {
          setClockModeState((cur) => (cur === 'realtime' ? 'demonstration' : cur));
          setSimulationTimeMs((cur) => (clockMode === 'realtime' || clockMode === 'demonstration' ? parsed : cur));
        } else if (clockMode === 'realtime') {
          setSimulationTimeMs(parsed);
        }
      }
      setBackendReferenceMode(refMode);
    },
    [clockMode],
  );

  const setClockMode = useCallback(
    (mode: SimulationClockMode) => {
      setClockModeState(mode);
      if (mode === 'demonstration') {
        setIsPlaying(false);
        if (backendReferenceTimeMs !== null) {
          setSimulationTimeMs(backendReferenceTimeMs);
        }
      } else if (mode === 'realtime') {
        setIsPlaying(false);
        setSimulationTimeMs(backendReferenceTimeMs ?? Date.now());
      } else if (mode === 'playback') {
        if (playbackWindow) {
          setSimulationTimeMs((cur) =>
            cur >= playbackWindow.startMs && cur <= playbackWindow.endMs ? cur : playbackWindow.startMs,
          );
        }
      }
    },
    [backendReferenceTimeMs, playbackWindow],
  );

  const seekSimulationTime = useCallback(
    (ms: number) => {
      if (!Number.isFinite(ms)) return;
      if (playbackWindow) {
        const clamped = Math.min(Math.max(ms, playbackWindow.startMs), playbackWindow.endMs);
        setSimulationTimeMs(clamped);
      } else {
        setSimulationTimeMs(ms);
      }
    },
    [playbackWindow],
  );

  const resetClock = useCallback(() => {
    setIsPlaying(false);
    if (clockMode === 'playback' && playbackWindow) {
      setSimulationTimeMs(playbackWindow.startMs);
    } else if (backendReferenceTimeMs !== null) {
      setSimulationTimeMs(backendReferenceTimeMs);
    } else {
      setSimulationTimeMs(Date.now());
    }
  }, [backendReferenceTimeMs, clockMode, playbackWindow]);

  useEffect(() => {
    if (clockMode !== 'playback' || !isPlaying || !playbackWindow) {
      return undefined;
    }
    let lastTick = performance.now();
    const interval = window.setInterval(() => {
      if (document.hidden) {
        lastTick = performance.now();
        return;
      }
      const now = performance.now();
      const dtMs = now - lastTick;
      lastTick = now;
      setSimulationTimeMs((cur) => {
        const next = cur + dtMs * playbackSpeed;
        if (next >= playbackWindow.endMs) {
          setIsPlaying(false);
          return playbackWindow.endMs;
        }
        return next;
      });
    }, 100);
    return () => window.clearInterval(interval);
  }, [clockMode, isPlaying, playbackSpeed, playbackWindow]);

  const value = useMemo<MissionControlContextValue>(
    () => ({
      activeTab,
      setActiveTab,
      selectedNoradId,
      selectSatellite,
      searchQuery,
      setSearchQuery,
      categoryVisibility,
      toggleCategory,
      showLabels,
      setShowLabels,
      showTrajectory,
      setShowTrajectory,
      trackSelected,
      setTrackSelected,
      cameraResetCounter,
      triggerCameraReset,
      clockMode,
      setClockMode,
      backendReferenceTimeMs,
      backendReferenceMode,
      syncBackendReferenceTime,
      simulationTimeMs,
      seekSimulationTime,
      isPlaying,
      setIsPlaying,
      playbackSpeed,
      setPlaybackSpeed,
      playbackWindow,
      setPlaybackWindow,
      resetClock,
      leftPanelOpen,
      setLeftPanelOpen,
      rightPanelOpen,
      setRightPanelOpen,
      datasetIdentity,
      setDatasetIdentity,
      conjunctionContext,
      setConjunctionContext,
      maneuverLink,
      setManeuverLink,
      flightDirectorContext,
      setFlightDirectorContext,
    }),
    [
      activeTab,
      selectedNoradId,
      selectSatellite,
      searchQuery,
      categoryVisibility,
      toggleCategory,
      showLabels,
      showTrajectory,
      trackSelected,
      cameraResetCounter,
      triggerCameraReset,
      clockMode,
      setClockMode,
      backendReferenceTimeMs,
      backendReferenceMode,
      syncBackendReferenceTime,
      simulationTimeMs,
      seekSimulationTime,
      isPlaying,
      playbackSpeed,
      playbackWindow,
      resetClock,
      leftPanelOpen,
      rightPanelOpen,
      datasetIdentity,
      conjunctionContext,
      maneuverLink,
      flightDirectorContext,
    ],
  );

  return <MissionControlContext.Provider value={value}>{children}</MissionControlContext.Provider>;
}

export function useMissionControl(): MissionControlContextValue {
  const ctx = useContext(MissionControlContext);
  if (!ctx) {
    throw new Error('useMissionControl must be used inside MissionControlProvider');
  }
  return ctx;
}
