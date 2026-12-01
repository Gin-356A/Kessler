import {
  Activity,
  Bot,
  Clock,
  FileText,
  Globe2,
  Orbit,
  Radio,
  ShieldAlert,
  WifiOff,
} from 'lucide-react';
import { Badge } from '@/components/ui/primitives';
import { formatUtcTimestamp } from '@/lib/coordinates';
import { cn } from '@/lib/utils';
import { type DashboardTab, useMissionControl } from '@/state/missionControlContext';
import type { AIStatusResponse, DataFreshness, DataSourceStatus, HealthResponse } from '@/types/api';

interface TopNavBarProps {
  health: HealthResponse | undefined;
  healthError: boolean;
  isFetchingHealth: boolean;
  offlineMode: boolean;
  dataSourceStatus: DataSourceStatus;
  freshness: DataFreshness;
  aiStatus: AIStatusResponse | undefined;
}

const NAV_ITEMS: Array<{ id: DashboardTab; label: string; icon: typeof Globe2; upcoming?: boolean }> = [
  { id: 'overview', label: 'Orbital Picture', icon: Globe2 },
  { id: 'conjunctions', label: 'Conjunctions', icon: ShieldAlert, upcoming: true },
  { id: 'maneuvers', label: 'Maneuvers', icon: Orbit, upcoming: true },
  { id: 'flight-director', label: 'Flight Director', icon: Bot, upcoming: true },
  { id: 'reports', label: 'Reports', icon: FileText, upcoming: true },
];

export function TopNavBar({
  health,
  healthError,
  isFetchingHealth,
  offlineMode,
  dataSourceStatus,
  freshness,
  aiStatus,
}: TopNavBarProps) {
  const { activeTab, setActiveTab, simulationTimeMs, clockMode, backendReferenceTimeMs } = useMissionControl();

  const isBackendConnected = Boolean(health && health.status === 'operational' && !healthError);

  return (
    <header className="flex h-12 shrink-0 items-center justify-between gap-3 border-b border-slate-800/90 bg-[#070d1d] px-3">
      <div className="flex items-center gap-4 min-w-0">
        <div className="flex items-center gap-2 shrink-0">
          <div className="flex h-7 w-7 items-center justify-center rounded border border-cyan-500/40 bg-cyan-950/50 text-cyan-300">
            <Radio className="h-4 w-4" aria-hidden="true" />
          </div>
          <div className="leading-tight">
            <div className="flex items-center gap-1.5">
              <span className="text-xs font-semibold tracking-wider text-slate-100 uppercase">Kessler</span>
              <span className="hidden sm:inline text-[10px] font-medium text-cyan-400/90 uppercase tracking-widest">
                STM Control
              </span>
            </div>
            <div className="hidden md:block text-[10px] text-slate-400">
              {health ? `v${health.version}` : 'Space Traffic Monitoring'}
            </div>
          </div>
        </div>

        <nav aria-label="Primary sections" className="flex items-center gap-1 overflow-x-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={cn(
                  'inline-flex items-center gap-1.5 rounded px-2.5 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer',
                  active
                    ? 'bg-cyan-950/70 text-cyan-200 border border-cyan-500/50'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/70 border border-transparent',
                )}
              >
                <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>{item.label}</span>
                {item.upcoming ? (
                  <span className="rounded bg-slate-800 px-1 py-0.2 text-[9px] font-semibold uppercase tracking-wide text-slate-400">
                    7B
                  </span>
                ) : null}
              </button>
            );
          })}
        </nav>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        <div
          className="hidden xl:flex items-center gap-1.5 rounded border border-slate-800 bg-slate-950/80 px-2.5 py-1 text-[11px] text-slate-300 tabular-nums"
          title={
            backendReferenceTimeMs
              ? `Backend reference: ${formatUtcTimestamp(backendReferenceTimeMs)}`
              : 'Simulation UTC clock'
          }
        >
          <Clock className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
          <span className="text-slate-400 uppercase text-[10px]">{clockMode}:</span>
          <span className="font-mono text-[11px] text-slate-100">{formatUtcTimestamp(simulationTimeMs)}</span>
        </div>

        {isBackendConnected ? (
          <Badge tone="emerald">
            <Activity className="h-3 w-3" aria-hidden="true" />
            <span>Backend Connected</span>
          </Badge>
        ) : (
          <Badge tone="red">
            <WifiOff className="h-3 w-3" aria-hidden="true" />
            <span>{isFetchingHealth ? 'Connecting...' : 'Backend Disconnected'}</span>
          </Badge>
        )}

        {offlineMode ? (
          <Badge tone="amber" className="hidden sm:inline-flex">
            <span>Offline Demo</span>
          </Badge>
        ) : null}

        <Badge
          tone={
            freshness === 'fresh' && dataSourceStatus === 'live'
              ? 'cyan'
              : freshness === 'stale' || dataSourceStatus === 'stale'
                ? 'amber'
                : 'neutral'
          }
          className="hidden sm:inline-flex"
        >
          <span>
            {dataSourceStatus} / {freshness}
          </span>
        </Badge>

        <Badge tone={aiStatus?.llm.enabled ? 'blue' : 'neutral'} className="hidden lg:inline-flex">
          <Bot className="h-3 w-3" aria-hidden="true" />
          <span>{aiStatus ? (aiStatus.llm.enabled ? 'AI Ready' : 'AI Disabled') : 'AI Unavailable'}</span>
        </Badge>
      </div>
    </header>
  );
}
