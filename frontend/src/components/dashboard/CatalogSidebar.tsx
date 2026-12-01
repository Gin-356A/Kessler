import { useMemo } from 'react';
import { ChevronLeft, ChevronRight, Eye, EyeOff, Search, X } from 'lucide-react';
import { Badge, Button, Input } from '@/components/ui/primitives';
import { cn } from '@/lib/utils';
import { useMissionControl } from '@/state/missionControlContext';
import type { OrbitalPosition, SatelliteCategory, SatelliteRecord, SatelliteSummaryResponse } from '@/types/api';

interface CatalogSidebarProps {
  summary: SatelliteSummaryResponse | undefined;
  satellites: readonly SatelliteRecord[];
  positionsByNorad: ReadonlyMap<number, OrbitalPosition>;
  selectedLimitCount: number;
  totalAvailableForPropagation: number;
  successfulPropagationCount: number;
  failedPropagationCount: number;
  isLoading: boolean;
  hasError: boolean;
}

const CATEGORY_META: Array<{
  key: SatelliteCategory;
  label: string;
  dotClass: string;
  badgeTone: 'cyan' | 'blue' | 'amber';
}> = [
  { key: 'iss', label: 'ISS', dotClass: 'bg-cyan-400', badgeTone: 'cyan' },
  { key: 'starlink', label: 'Starlink', dotClass: 'bg-blue-400', badgeTone: 'blue' },
  { key: 'debris', label: 'Debris', dotClass: 'bg-amber-400', badgeTone: 'amber' },
];

export function CatalogSidebar({
  summary,
  satellites,
  positionsByNorad,
  selectedLimitCount,
  totalAvailableForPropagation,
  successfulPropagationCount,
  failedPropagationCount,
  isLoading,
  hasError,
}: CatalogSidebarProps) {
  const {
    leftPanelOpen,
    setLeftPanelOpen,
    selectedNoradId,
    selectSatellite,
    searchQuery,
    setSearchQuery,
    categoryVisibility,
    toggleCategory,
  } = useMissionControl();

  const filteredSatellites = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return satellites.filter((sat) => {
      if (!categoryVisibility[sat.category]) return false;
      if (!q) return true;
      return sat.object_name.toLowerCase().includes(q) || String(sat.norad_cat_id).includes(q);
    });
  }, [satellites, categoryVisibility, searchQuery]);

  const invalidSkyfieldCount = useMemo(
    () => satellites.reduce((acc, s) => (s.skyfield_valid ? acc : acc + 1), 0),
    [satellites],
  );

  if (!leftPanelOpen) {
    return (
      <aside className="flex flex-col items-center border-r border-slate-800/90 bg-[#070d1d] py-2 px-1">
        <Button
          size="icon"
          variant="ghost"
          onClick={() => setLeftPanelOpen(true)}
          aria-label="Open catalog panel"
          title="Open catalog panel"
        >
          <ChevronRight className="h-4 w-4" />
        </Button>
      </aside>
    );
  }

  return (
    <aside
      aria-label="Catalog and Filters"
      className="flex w-full md:w-72 lg:w-80 shrink-0 flex-col border-b md:border-b-0 md:border-r border-slate-800/90 bg-[#070d1d] min-h-0 max-h-72 md:max-h-none"
    >
      <div className="flex items-center justify-between border-b border-slate-800/80 px-3 py-2">
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">Catalog</h2>
          <p className="text-[10px] text-slate-400">Authoritative tracked objects</p>
        </div>
        <Button
          size="icon"
          variant="ghost"
          onClick={() => setLeftPanelOpen(false)}
          aria-label="Collapse catalog panel"
          title="Collapse catalog panel"
        >
          <ChevronLeft className="h-4 w-4" />
        </Button>
      </div>

      <div className="grid grid-cols-2 gap-1.5 border-b border-slate-800/80 p-2.5 text-[11px] tabular-nums">
        <div className="rounded border border-slate-800 bg-slate-950/70 px-2 py-1.5">
          <div className="text-[10px] text-slate-400 uppercase">Total Catalog</div>
          <div className="font-mono text-sm font-semibold text-slate-100">
            {summary ? summary.total_tracked : '—'}
          </div>
        </div>
        <div className="rounded border border-slate-800 bg-slate-950/70 px-2 py-1.5">
          <div className="text-[10px] text-slate-400 uppercase">Loaded / Displayed</div>
          <div className="font-mono text-sm font-semibold text-cyan-300">
            {satellites.length} / {filteredSatellites.length}
          </div>
        </div>
        <div className="rounded border border-slate-800 bg-slate-950/70 px-2 py-1.5">
          <div className="text-[10px] text-slate-400 uppercase">Propagated</div>
          <div className="font-mono text-xs font-medium text-slate-200">
            {successfulPropagationCount} / {selectedLimitCount || totalAvailableForPropagation}
          </div>
        </div>
        <div className="rounded border border-slate-800 bg-slate-950/70 px-2 py-1.5">
          <div className="text-[10px] text-slate-400 uppercase">Invalid / Failed</div>
          <div
            className={cn(
              'font-mono text-xs font-medium',
              failedPropagationCount + invalidSkyfieldCount > 0 ? 'text-amber-300' : 'text-slate-300',
            )}
          >
            {invalidSkyfieldCount} inv / {failedPropagationCount} fail
          </div>
        </div>
      </div>

      {summary && totalAvailableForPropagation > selectedLimitCount && selectedLimitCount > 0 ? (
        <div className="border-b border-amber-500/30 bg-amber-950/25 px-3 py-1.5 text-[10px] text-amber-200">
          Propagation capped at {selectedLimitCount} of {totalAvailableForPropagation} objects per backend limit.
        </div>
      ) : null}

      <div className="space-y-2 border-b border-slate-800/80 p-2.5">
        <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
          Category Legend &amp; Visibility
        </div>
        <div className="flex flex-col gap-1">
          {CATEGORY_META.map((cat) => {
            const visible = categoryVisibility[cat.key];
            const count =
              cat.key === 'iss'
                ? summary?.iss_count
                : cat.key === 'starlink'
                  ? summary?.starlink_count
                  : summary?.debris_count;
            return (
              <button
                key={cat.key}
                type="button"
                onClick={() => toggleCategory(cat.key)}
                aria-pressed={visible}
                className={cn(
                  'flex items-center justify-between gap-2 rounded border px-2.5 py-1 text-[11px] transition-colors cursor-pointer',
                  visible
                    ? 'border-slate-700 bg-slate-900/90 text-slate-100'
                    : 'border-slate-800/70 bg-slate-950/60 text-slate-500',
                )}
              >
                <span className="flex items-center gap-2">
                  <span className={cn('h-2 w-2 rounded-full shrink-0', visible ? cat.dotClass : 'bg-slate-600')} />
                  <span>{cat.label}</span>
                </span>
                <span className="flex items-center gap-1.5 tabular-nums text-[10px]">
                  <span className="font-mono text-slate-300">{count ?? '—'}</span>
                  {visible ? <Eye className="h-3 w-3 text-slate-400" /> : <EyeOff className="h-3 w-3" />}
                </span>
              </button>
            );
          })}
        </div>

        <div className="relative">
          <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
          <Input
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search name or NORAD ID..."
            aria-label="Search satellites by name or NORAD ID"
            className="pl-8 pr-7"
          />
          {searchQuery ? (
            <button
              type="button"
              onClick={() => setSearchQuery('')}
              aria-label="Clear search"
              className="absolute right-2 top-2 text-slate-400 hover:text-slate-200 cursor-pointer"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          ) : null}
        </div>
      </div>

      <div className="flex-1 overflow-y-auto min-h-0 divide-y divide-slate-800/60">
        {isLoading && satellites.length === 0 ? (
          <div className="p-4 text-xs text-slate-400">Loading catalog from backend...</div>
        ) : hasError && satellites.length === 0 ? (
          <div className="p-4 text-xs text-red-300">
            Catalog unavailable. Check backend connectivity.
          </div>
        ) : filteredSatellites.length === 0 ? (
          <div className="p-4 text-xs text-slate-400">No objects match current category and search filters.</div>
        ) : (
          filteredSatellites.map((sat) => {
            const isSelected = sat.norad_cat_id === selectedNoradId;
            const pos = positionsByNorad.get(sat.norad_cat_id);
            const meta = CATEGORY_META.find((c) => c.key === sat.category);
            return (
              <button
                key={sat.norad_cat_id}
                type="button"
                onClick={() => selectSatellite(sat.norad_cat_id)}
                className={cn(
                  'w-full text-left px-3 py-2 transition-colors flex items-center justify-between gap-2 cursor-pointer',
                  isSelected
                    ? 'bg-cyan-950/60 border-l-2 border-l-cyan-400'
                    : 'hover:bg-slate-900/70 border-l-2 border-l-transparent',
                )}
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <span className="truncate text-xs font-medium text-slate-100">{sat.object_name}</span>
                    {!sat.skyfield_valid ? (
                      <Badge tone="amber">Invalid OMM</Badge>
                    ) : null}
                  </div>
                  <div className="mt-0.5 flex items-center gap-2 text-[10px] text-slate-400 tabular-nums font-mono">
                    <span>NORAD {sat.norad_cat_id}</span>
                    {pos ? <span>{pos.geographic.altitude_km.toFixed(1)} km</span> : <span>No pos</span>}
                  </div>
                </div>
                <Badge tone={meta?.badgeTone ?? 'neutral'}>{sat.category}</Badge>
              </button>
            );
          })
        )}
      </div>
    </aside>
  );
}
