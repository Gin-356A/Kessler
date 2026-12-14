import { useEffect, useMemo, useRef, useState } from 'react';
import { Check, Command, Compass, Copy, Layers, Search, X } from 'lucide-react';
import { Badge, Button, Input } from '@/components/ui/primitives';
import { formatCategoryLabel } from '@/lib/coordinates';
import { closeModalDialog, isDialogBackdropClick, openModalDialog } from '@/lib/dialog';
import { type DashboardTab, useMissionControl } from '@/state/missionControlContext';
import type { SatelliteRecord } from '@/types/api';

const PAGE_ACTIONS: Array<{ tab: DashboardTab; label: string; description: string }> = [
  { tab: 'landing', label: 'Orbital introduction', description: 'Return to opening orbital sequence' },
  { tab: 'earth-orbit', label: 'Orbital Picture', description: 'Daylight Earth with tracked constellations' },
  { tab: 'conjunctions', label: 'Conjunctions', description: 'Close-approach timeline, encounter scrubber and risk' },
  { tab: 'maneuvers', label: 'Maneuvers', description: 'Baseline vs maneuvered trajectory laboratory' },
  { tab: 'flight-director', label: 'Kessler Intelligence', description: 'Verified physics facts and handbook briefings' },
  { tab: 'reports', label: 'Reports', description: 'Printable black-on-white analysis dossier' },
  { tab: 'analytics', label: 'Analytics', description: 'Orbital altitude distributions and element age' },
];

export function CommandPalette({ satellites = [] }: { satellites?: readonly SatelliteRecord[] }) {
  const {
    commandPaletteOpen,
    setCommandPaletteOpen,
    setActiveTab,
    selectedNoradId,
    secondaryNoradId,
    selectSatellite,
    clearSelection,
    triggerFlyTo,
    globeLighting,
    setGlobeLighting,
    showLabels,
    setShowLabels,
    showTrajectory,
    setShowTrajectory,
    showNadirTracks,
    setShowNadirTracks,
    getShareUrl,
  } = useMissionControl();

  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [query, setQuery] = useState('');
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (commandPaletteOpen) {
      openModalDialog(dialog);
      window.requestAnimationFrame(() => inputRef.current?.focus());
    } else {
      closeModalDialog(dialog);
    }
  }, [commandPaletteOpen]);

  useEffect(() => {
    const onGlobalKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCommandPaletteOpen(!commandPaletteOpen);
      }
    };
    window.addEventListener('keydown', onGlobalKey);
    return () => window.removeEventListener('keydown', onGlobalKey);
  }, [commandPaletteOpen, setCommandPaletteOpen]);

  const matchedPages = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return PAGE_ACTIONS;
    return PAGE_ACTIONS.filter(
      (p) => p.label.toLowerCase().includes(q) || p.description.toLowerCase().includes(q),
    );
  }, [query]);

  const matchedSatellites = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return satellites.slice(0, 8);
    return satellites
      .filter((s) => s.object_name.toLowerCase().includes(q) || String(s.norad_cat_id).includes(q))
      .slice(0, 12);
  }, [query, satellites]);

  const closeAndRun = (fn: () => void) => {
    fn();
    setQuery('');
    setCommandPaletteOpen(false);
  };

  const handleCopyShareUrl = async () => {
    const url = getShareUrl();
    if (!url || typeof navigator === 'undefined' || !navigator.clipboard) return;
    try {
      await navigator.clipboard.writeText(url);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard declined cleanly
    }
  };

  return (
    <dialog
      ref={dialogRef}
      closedby="any"
      onClick={(e) => {
        if (isDialogBackdropClick(dialogRef.current, e)) setCommandPaletteOpen(false);
      }}
      onClose={() => setCommandPaletteOpen(false)}
      aria-labelledby="command-palette-title"
      className="glass-popover pointer-events-auto m-auto mt-16 w-[min(680px,calc(100%-24px))] rounded-2xl p-0 text-[#0B1220] backdrop:bg-[#0B1220]/30"
    >
      {commandPaletteOpen ? (
        <div className="divide-y divide-[#0B1220]/12">
          <div className="flex items-center gap-3 px-4 py-3">
            <Search className="h-5 w-5 text-[#0B1220] shrink-0" aria-hidden="true" />
            <h2 id="command-palette-title" className="visually-hidden">
              Command palette
            </h2>
            <Input
              ref={inputRef}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search spacecraft by name or NORAD ID, jump page, or toggle layers..."
              aria-label="Command palette search"
              className="border-transparent bg-transparent px-0 text-base focus:border-transparent"
            />
            <Button
              size="sm"
              variant="ghost"
              onClick={() => setCommandPaletteOpen(false)}
              aria-label="Close command palette"
            >
              Close
            </Button>
          </div>

          <div className="scrollable-region max-h-[62vh] overflow-y-auto p-5 space-y-6 text-base">
            <div className="space-y-2.5">
              <div className="flex items-center gap-2 px-1 text-sm font-medium text-[#3B4558]">
                <Compass className="h-4 w-4 text-[#0B1220]" aria-hidden="true" />
                <span>Workspaces</span>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                {matchedPages.map((p) => (
                  <button
                    key={p.tab}
                    type="button"
                    onClick={() => closeAndRun(() => setActiveTab(p.tab))}
                    className="min-h-12 rounded-xl border border-[#0B1220]/14 bg-[#FFFFFF]/80 px-4 py-3 text-left hover:border-[#0B1220] hover:bg-[#FFFFFF] transition-colors cursor-pointer"
                  >
                    <div className="font-semibold text-[#0B1220]">{p.label}</div>
                    <div className="mt-0.5 text-sm text-[#3B4558] truncate">{p.description}</div>
                  </button>
                ))}
              </div>
            </div>

            {matchedSatellites.length > 0 ? (
              <div className="space-y-2.5">
                <div className="flex items-center gap-2 px-1 text-sm font-medium text-[#3B4558]">
                  <Command className="h-4 w-4 text-[#0B1220]" aria-hidden="true" />
                  <span>Tracked catalog ({matchedSatellites.length})</span>
                </div>
                <div className="divide-y divide-[#0B1220]/10 rounded-xl border border-[#0B1220]/14 bg-[#FFFFFF] overflow-hidden">
                  {matchedSatellites.map((sat) => (
                    <button
                      key={sat.norad_cat_id}
                      type="button"
                      onClick={() =>
                        closeAndRun(() => {
                          selectSatellite(sat.norad_cat_id);
                          setActiveTab('earth-orbit');
                          triggerFlyTo();
                        })
                      }
                      className="min-h-12 w-full flex items-center justify-between gap-3 px-4 py-3 text-left hover:bg-[#F3F5F9] cursor-pointer"
                    >
                      <span className="font-medium text-[#0B1220] truncate">{sat.object_name}</span>
                      <span className="flex items-center gap-2.5 shrink-0">
                        <Badge tone={sat.category === 'iss' ? 'amber' : sat.category === 'debris' ? 'coral' : 'periwinkle'}>
                          {formatCategoryLabel(sat.category)}
                        </Badge>
                        <span className="text-sm text-[#3B4558] tabular-nums">NORAD {sat.norad_cat_id}</span>
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            ) : null}

            <div className="space-y-2.5">
              <div className="flex items-center gap-2 px-1 text-sm font-medium text-[#3B4558]">
                <Layers className="h-4 w-4 text-[#0B1220]" aria-hidden="true" />
                <span>Layers and view sharing</span>
              </div>
              <div className="flex flex-wrap gap-2.5">
                <Button
                  size="sm"
                  variant={globeLighting ? 'activeGlass' : 'default'}
                  onClick={() => closeAndRun(() => setGlobeLighting(!globeLighting))}
                >
                  Sunlight lighting: {globeLighting ? 'On' : 'Off'}
                </Button>
                <Button
                  size="sm"
                  variant={showLabels ? 'activeGlass' : 'default'}
                  onClick={() => closeAndRun(() => setShowLabels(!showLabels))}
                >
                  Labels: {showLabels ? 'On' : 'Off'}
                </Button>
                <Button
                  size="sm"
                  variant={showTrajectory ? 'activeGlass' : 'default'}
                  onClick={() => closeAndRun(() => setShowTrajectory(!showTrajectory))}
                >
                  Orbit track: {showTrajectory ? 'On' : 'Off'}
                </Button>
                <Button
                  size="sm"
                  variant={showNadirTracks ? 'activeGlass' : 'default'}
                  onClick={() => closeAndRun(() => setShowNadirTracks(!showNadirTracks))}
                >
                  Nadir beam: {showNadirTracks ? 'On' : 'Off'}
                </Button>
                <Button size="sm" variant="default" onClick={() => void handleCopyShareUrl()}>
                  {copied ? <Check className="h-4 w-4 text-[#0B1220]" aria-hidden="true" /> : <Copy className="h-4 w-4 text-[#0B1220]" aria-hidden="true" />}
                  <span>{copied ? 'Link copied' : 'Copy view link'}</span>
                </Button>
                {selectedNoradId !== null || secondaryNoradId !== null ? (
                  <Button
                    size="sm"
                    variant="default"
                    onClick={() => closeAndRun(clearSelection)}
                    aria-label="Unselect object"
                  >
                    <X className="h-4 w-4 text-[#0B1220]" aria-hidden="true" />
                    <span>Unselect object</span>
                  </Button>
                ) : null}
              </div>
            </div>
          </div>
        </div>
      ) : null}
    </dialog>
  );
}
