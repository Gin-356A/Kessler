import { Pause, Play, RotateCcw, Route, Tag } from 'lucide-react';
import { Button } from '@/components/ui/primitives';
import { formatUtcTimestamp } from '@/lib/coordinates';
import { type PlaybackSpeed, type SimulationClockMode, useMissionControl } from '@/state/missionControlContext';

const SPEEDS: PlaybackSpeed[] = [1, 10, 60, 300];

export function ClockControlsBar({ offlineMode }: { offlineMode: boolean }) {
  const {
    clockMode,
    setClockMode,
    isPlaying,
    setIsPlaying,
    playbackSpeed,
    setPlaybackSpeed,
    playbackWindow,
    simulationTimeMs,
    seekSimulationTime,
    resetClock,
    showLabels,
    setShowLabels,
    showTrajectory,
    setShowTrajectory,
    triggerCameraReset,
    selectedNoradId,
  } = useMissionControl();

  const canPlayback = Boolean(playbackWindow && selectedNoradId !== null);
  const progressPct =
    playbackWindow && playbackWindow.endMs > playbackWindow.startMs
      ? Math.min(
          100,
          Math.max(0, ((simulationTimeMs - playbackWindow.startMs) / (playbackWindow.endMs - playbackWindow.startMs)) * 100),
        )
      : 0;

  return (
    <footer className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/90 bg-[#070d1d] px-3 py-1.5 text-xs">
      <div className="flex flex-wrap items-center gap-2">
        <div role="group" aria-label="Simulation clock mode" className="inline-flex rounded border border-slate-800 bg-slate-950 p-0.5">
          {(['realtime', 'demonstration', 'playback'] as SimulationClockMode[]).map((m) => {
            const disabled = (m === 'realtime' && offlineMode) || (m === 'playback' && !canPlayback);
            const active = clockMode === m;
            return (
              <button
                key={m}
                type="button"
                disabled={disabled}
                onClick={() => setClockMode(m)}
                className={`rounded px-2 py-0.5 text-[11px] font-medium capitalize transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed ${
                  active ? 'bg-cyan-950 text-cyan-200 border border-cyan-500/40' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {m === 'demonstration' ? 'Fixed Demo' : m === 'realtime' ? 'Real-Time' : 'Playback'}
              </button>
            );
          })}
        </div>

        {clockMode === 'playback' && playbackWindow ? (
          <div className="flex items-center gap-2">
            <Button
              size="icon"
              variant="primary"
              onClick={() => setIsPlaying(!isPlaying)}
              aria-label={isPlaying ? 'Pause playback' : 'Play trajectory'}
            >
              {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            </Button>
            <Button size="icon" variant="default" onClick={resetClock} aria-label="Reset playback">
              <RotateCcw className="h-3.5 w-3.5" />
            </Button>
            <div className="flex items-center gap-1">
              {SPEEDS.map((sp) => (
                <button
                  key={sp}
                  type="button"
                  onClick={() => setPlaybackSpeed(sp)}
                  className={`rounded border px-1.5 py-0.5 text-[10px] font-mono tabular-nums cursor-pointer ${
                    playbackSpeed === sp
                      ? 'border-cyan-500/60 bg-cyan-950/60 text-cyan-200'
                      : 'border-slate-800 bg-slate-950 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {sp}x
                </button>
              ))}
            </div>
            <input
              type="range"
              aria-label="Trajectory playback timestamp"
              min={playbackWindow.startMs}
              max={playbackWindow.endMs}
              step={1000}
              value={Math.min(Math.max(simulationTimeMs, playbackWindow.startMs), playbackWindow.endMs)}
              onChange={(e) => seekSimulationTime(Number(e.target.value))}
              className="w-28 sm:w-44 accent-cyan-400 cursor-pointer"
            />
            <span className="hidden md:inline font-mono text-[10px] text-slate-400 tabular-nums">
              {progressPct.toFixed(0)}%
            </span>
          </div>
        ) : (
          <span className="text-[11px] text-slate-400 font-mono tabular-nums">
            {clockMode === 'demonstration'
              ? `Fixed Ref: ${formatUtcTimestamp(simulationTimeMs)}`
              : `UTC Ref: ${formatUtcTimestamp(simulationTimeMs)}`}
          </span>
        )}
      </div>

      <div className="flex items-center gap-1.5">
        <Button
          size="sm"
          variant={showLabels ? 'primary' : 'default'}
          onClick={() => setShowLabels(!showLabels)}
          aria-pressed={showLabels}
        >
          <Tag className="h-3 w-3" />
          <span>Labels</span>
        </Button>
        <Button
          size="sm"
          variant={showTrajectory ? 'primary' : 'default'}
          onClick={() => setShowTrajectory(!showTrajectory)}
          aria-pressed={showTrajectory}
        >
          <Route className="h-3 w-3" />
          <span>Predicted Path</span>
        </Button>
        <Button size="sm" variant="default" onClick={triggerCameraReset}>
          <RotateCcw className="h-3 w-3" />
          <span>Reset Camera</span>
        </Button>
      </div>
    </footer>
  );
}
