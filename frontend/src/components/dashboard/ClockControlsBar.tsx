import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import { Pause, Play, RotateCcw } from 'lucide-react';
import { Button } from '@/components/ui/primitives';
import { MOTION_EASE } from '@/components/ui/motion';
import { formatUtcTimestamp } from '@/lib/coordinates';
import { cn } from '@/lib/utils';
import {
  type PlaybackSpeed,
  type SimulationClockMode,
  useMissionControl,
} from '@/state/missionControlContext';

const SPEEDS: PlaybackSpeed[] = [1, 10, 60, 300];

export function ClockControlsBar({ offlineMode }: { offlineMode: boolean }) {
  const {
    selectedNoradId,
    clockMode,
    setClockMode,
    simulationTimeMs,
    seekSimulationTime,
    isPlaying,
    setIsPlaying,
    playbackSpeed,
    setPlaybackSpeed,
    playbackWindow,
    resetClock,
  } = useMissionControl();

  const prefersReduced = useReducedMotion();

  if (selectedNoradId === null) {
    return null;
  }

  const canPlayback = Boolean(playbackWindow && playbackWindow.endMs > playbackWindow.startMs);
  const progressPct =
    playbackWindow && playbackWindow.endMs > playbackWindow.startMs
      ? Math.min(
          100,
          Math.max(0, ((simulationTimeMs - playbackWindow.startMs) / (playbackWindow.endMs - playbackWindow.startMs)) * 100),
        )
      : 0;

  return (
    <motion.div
      initial={prefersReduced ? false : { opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.24, ease: MOTION_EASE }}
      className="glass-nav pointer-events-auto mx-3 lg:mx-0 flex flex-wrap items-center justify-between gap-2.5 rounded-2xl px-3 py-2 text-base lg:absolute lg:bottom-4 lg:left-1/2 lg:-translate-x-1/2 lg:w-max lg:max-w-[calc(100%-32px)] z-20"
    >
      <div
        role="group"
        aria-label="Simulation clock mode"
        className="grid grid-cols-3 w-full sm:inline-flex sm:w-auto rounded-2xl border border-[#0B1220]/14 bg-[#FFFFFF]/80 p-1 gap-1"
      >
        {(['realtime', 'demonstration', 'playback'] as SimulationClockMode[]).map((m) => {
          const disabled = m === 'playback' && !canPlayback;
          const active = clockMode === m;
          const buttonTitle =
            m === 'playback' && !canPlayback
              ? 'Waiting for selected object trajectory to enable playback'
              : m === 'realtime'
                ? offlineMode
                  ? 'Track live UTC using SGP4 on cached orbital elements (live CelesTrak sync paused offline)'
                  : 'Follow live UTC clock and refresh orbital positions every 30 s'
                : m === 'demonstration'
                  ? 'Pin globe and telemetry to the backend reference snapshot'
                  : 'Play or scrub along the selected object trajectory';
          return (
            <button
              key={m}
              type="button"
              disabled={disabled}
              title={buttonTitle}
              onClick={() => setClockMode(m)}
              aria-pressed={active}
              className={cn(
                'glass-control-item relative min-h-12 h-12 rounded-[14px] px-2.5 sm:px-4 text-sm sm:text-base cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed whitespace-nowrap flex items-center justify-center',
                active ? 'text-[#0B1220] font-semibold' : 'text-[#3B4558] hover:text-[#0B1220]',
              )}
            >
              {prefersReduced ? (
                <AnimatePresence initial={false}>
                  {active ? (
                    <motion.span
                      key={m}
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      exit={{ opacity: 0 }}
                      transition={{ duration: 0.12 }}
                      className="glass-active-pill pointer-events-none absolute inset-0"
                    />
                  ) : null}
                </AnimatePresence>
              ) : active ? (
                <motion.span
                  layoutId="kessler-clock-mode-indicator"
                  transition={{ duration: 0.4, ease: [0.2, 0, 0, 1] }}
                  className="glass-active-pill pointer-events-none absolute inset-0"
                />
              ) : null}
              <span className="relative z-10">
                {m === 'demonstration' ? 'Fixed demo' : m === 'realtime' ? 'Real-time' : 'Playback'}
              </span>
            </button>
          );
        })}
      </div>

      {clockMode === 'playback' && playbackWindow ? (
        <div className="flex flex-wrap items-center gap-2.5">
          <Button
            size="sm"
            variant="primary"
            className="px-4"
            onClick={() => {
              if (!isPlaying && simulationTimeMs >= playbackWindow.endMs - 500) {
                seekSimulationTime(playbackWindow.startMs);
              }
              setIsPlaying(!isPlaying);
            }}
            aria-label={isPlaying ? 'Pause playback' : 'Play trajectory'}
            title="Play or pause (Space)"
          >
            {isPlaying ? <Pause className="h-4 w-4" aria-hidden="true" /> : <Play className="h-4 w-4" aria-hidden="true" />}
            <span>{isPlaying ? 'Pause' : 'Play'}</span>
          </Button>
          <Button
            size="sm"
            variant="default"
            onClick={resetClock}
            aria-label="Reset playback"
          >
            <RotateCcw className="h-4 w-4" aria-hidden="true" />
            <span>Reset</span>
          </Button>
          <div className="flex items-center gap-1">
            {SPEEDS.map((sp) => (
              <button
                key={sp}
                type="button"
                aria-pressed={playbackSpeed === sp}
                onClick={() => setPlaybackSpeed(sp)}
                className={cn(
                  'glass-control-item min-h-12 h-12 rounded-[14px] px-3 text-base tabular-nums cursor-pointer',
                  playbackSpeed === sp
                    ? 'glass-active-pill text-[#0B1220] font-semibold'
                    : 'text-[#3B4558] hover:text-[#0B1220]',
                )}
              >
                {sp}x
              </button>
            ))}
          </div>
          <div className="min-h-12 flex items-center">
            <input
              type="range"
              aria-label="Trajectory playback timestamp"
              min={playbackWindow.startMs}
              max={playbackWindow.endMs}
              step={1000}
              value={Math.min(Math.max(simulationTimeMs, playbackWindow.startMs), playbackWindow.endMs)}
              onChange={(e) => seekSimulationTime(Number(e.target.value))}
              className="w-32 sm:w-40 accent-[#0B1220] cursor-pointer"
            />
          </div>
          <span className="text-base text-[#3B4558] tabular-nums">
            {progressPct.toFixed(0)}%
          </span>
          <span className="text-base font-medium text-[#0B1220] tabular-nums pr-1">
            {formatUtcTimestamp(simulationTimeMs).slice(11, 20)} UTC
          </span>
        </div>
      ) : (
        <span className="text-base font-medium text-[#0B1220] tabular-nums px-2">
          {formatUtcTimestamp(simulationTimeMs).slice(11, 20)} UTC
        </span>
      )}
    </motion.div>
  );
}
