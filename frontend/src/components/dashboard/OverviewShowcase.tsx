import { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import { Crosshair, Layers, RotateCcw, Route, SlidersHorizontal, Sun, Tag, X } from 'lucide-react';
import { CesiumGlobe } from '@/components/globe/CesiumGlobe';
import { GlobeErrorBoundary } from '@/components/globe/GlobeErrorBoundary';
import { CatalogSidebar } from '@/components/dashboard/CatalogSidebar';
import { ClockControlsBar } from '@/components/dashboard/ClockControlsBar';
import { TelemetrySidebar } from '@/components/dashboard/TelemetrySidebar';
import { MOTION_EASE } from '@/components/ui/motion';
import { Button, Select } from '@/components/ui/primitives';
import { cn } from '@/lib/utils';
import {
  type GlobeImageryStyle,
  type GlobeViewPreset,
  useMissionControl,
} from '@/state/missionControlContext';
import type {
  OrbitPredictionResponse,
  OrbitalPosition,
  SatelliteCategory,
  SatelliteRecord,
  SatelliteSummaryResponse,
  SingleOrbitPositionResponse,
} from '@/types/api';

interface OverviewShowcaseProps {
  summary: SatelliteSummaryResponse | undefined;
  satellites: readonly SatelliteRecord[];
  positions: readonly OrbitalPosition[];
  positionsByNorad: ReadonlyMap<number, OrbitalPosition>;
  selectedLimitCount: number;
  totalAvailableForPropagation: number;
  successfulPropagationCount: number;
  failedPropagationCount: number;
  warnings: readonly string[];
  searchInputRef: React.RefObject<HTMLInputElement | null>;
  satellitesLoading: boolean;
  satellitesError: boolean;
  selectedRecord: SatelliteRecord | undefined;
  selectedBatchPos: OrbitalPosition | undefined;
  singlePosition: SingleOrbitPositionResponse | undefined;
  singlePositionError: string | null;
  trajectory: OrbitPredictionResponse | undefined;
  secondaryTrajectory: OrbitPredictionResponse | undefined;
  trajectoryLoading: boolean;
  trajectoryError: string | null;
  offlineMode: boolean;
  renderGlobe?: boolean;
}

const VIEW_PRESETS: Array<{ key: GlobeViewPreset; label: string }> = [
  { key: 'global', label: 'Global' },
  { key: 'terminator', label: 'Terminator' },
  { key: 'polar', label: 'Polar' },
];

const CATEGORY_CONTROLS: Array<{
  key: SatelliteCategory;
  label: string;
  glyph: string;
  colorClass: string;
}> = [
  { key: 'iss', label: 'ISS', glyph: '○', colorClass: 'text-[#946200]' },
  { key: 'starlink', label: 'Starlink', glyph: '△', colorClass: 'text-[#2F4BC0]' },
  { key: 'debris', label: 'Debris', glyph: '×', colorClass: 'text-[#C2410C]' },
];

export function OverviewShowcase(props: OverviewShowcaseProps) {
  const {
    leftPanelOpen,
    setLeftPanelOpen,
    rightPanelOpen,
    setRightPanelOpen,
    selectedNoradId,
    secondaryNoradId,
    clearSelection,
    triggerFlyTo,
    triggerCameraReset,
    cameraPreset,
    selectCameraPreset,
    globeStyle,
    setGlobeStyle,
    globeLighting,
    setGlobeLighting,
    showLabels,
    setShowLabels,
    showTrajectory,
    setShowTrajectory,
    showNadirTracks,
    setShowNadirTracks,
    categoryVisibility,
    toggleCategory,
  } = useMissionControl();

  const prefersReduced = useReducedMotion();
  const [leftWidthPx, setLeftWidthPx] = useState(312);
  const [rightWidthPx, setRightWidthPx] = useState(384);
  const [mobileSheet, setMobileSheet] = useState<'none' | 'catalog' | 'telemetry'>('none');
  const [viewMenuOpen, setViewMenuOpen] = useState(false);
  const viewMenuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!viewMenuOpen) return undefined;
    const onPointerDown = (e: MouseEvent) => {
      if (viewMenuRef.current && !viewMenuRef.current.contains(e.target as Node)) {
        setViewMenuOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setViewMenuOpen(false);
    };
    window.addEventListener('mousedown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('mousedown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [viewMenuOpen]);

  return (
    <div id="main-workspace" className="flex-1 bg-transparent flex flex-col lg:pointer-events-none">
      {/* Black Rounded Earth Observatory Stage */}
      <div className="relative flex flex-col gap-2 pb-3 lg:pb-0 lg:block lg:h-full bg-transparent overflow-hidden lg:pointer-events-none">
        {props.renderGlobe !== false ? (
          <div id="live-workbench" className="relative flex-1 lg:absolute lg:inset-0 lg:pointer-events-auto flex min-h-[360px]">
            <GlobeErrorBoundary>
              <CesiumGlobe
                viewVariant="observatory"
                positions={props.positions}
                trajectory={props.trajectory}
                secondaryTrajectory={props.secondaryTrajectory}
              />
            </GlobeErrorBoundary>
          </div>
        ) : (
          <div id="live-workbench" className="hidden lg:block lg:pointer-events-none lg:absolute lg:inset-0" />
        )}

        {/* Top-Left Minimal Controls: Objects drawer toggle + Single View popover */}
        <div className="pointer-events-auto flex flex-wrap items-center gap-2.5 px-3 pt-2 lg:p-0 lg:absolute lg:top-4 lg:left-4 z-30">
          <Button
            size="sm"
            variant={leftPanelOpen || mobileSheet === 'catalog' ? 'activeGlassStandalone' : 'glass'}
            onClick={() => {
              if (typeof window !== 'undefined' && window.innerWidth < 1024) {
                setMobileSheet((m) => (m === 'catalog' ? 'none' : 'catalog'));
              } else {
                setLeftPanelOpen(!leftPanelOpen);
              }
            }}
            aria-expanded={leftPanelOpen || mobileSheet === 'catalog'}
            className="rounded-[14px] shadow-sm"
          >
            <Layers className="h-4 w-4" aria-hidden="true" />
            <span>Objects</span>
            <span className="tabular-nums opacity-80">
              {props.summary?.total_tracked ?? props.satellites.length}
            </span>
          </Button>

          {selectedNoradId !== null ? (
            <Button
              size="sm"
              variant={mobileSheet === 'telemetry' || rightPanelOpen ? 'activeGlassStandalone' : 'glass'}
              className="rounded-[14px] shadow-sm"
              onClick={() => {
                const opening = !(mobileSheet === 'telemetry' || (mobileSheet !== 'catalog' && rightPanelOpen));
                setMobileSheet(opening ? 'telemetry' : 'none');
                setRightPanelOpen(opening);
              }}
            >
              <Crosshair className="h-4 w-4" aria-hidden="true" />
              <span>Inspector</span>
            </Button>
          ) : null}

          {selectedNoradId !== null || secondaryNoradId !== null ? (
            <Button
              size="sm"
              variant="glass"
              onClick={() => {
                setMobileSheet('none');
                clearSelection();
              }}
              aria-label="Unselect object"
              title="Unselect current object so nothing is selected (Esc)"
              className="rounded-[14px] shadow-sm"
            >
              <X className="h-4 w-4" aria-hidden="true" />
              <span>Unselect</span>
            </Button>
          ) : null}

          <div ref={viewMenuRef} className="relative">
            <Button
              size="sm"
              variant={viewMenuOpen ? 'activeGlassStandalone' : 'glass'}
              onClick={() => setViewMenuOpen((v) => !v)}
              aria-expanded={viewMenuOpen}
              aria-haspopup="dialog"
              className="rounded-[14px] shadow-sm"
            >
              <SlidersHorizontal className="h-4 w-4" aria-hidden="true" />
              <span>View</span>
            </Button>

            <AnimatePresence>
              {viewMenuOpen ? (
                <motion.div
                  role="dialog"
                  aria-label="Earth view settings"
                  initial={prefersReduced ? false : { opacity: 0, y: -4, scale: 0.985 }}
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  exit={prefersReduced ? undefined : { opacity: 0, y: -4, scale: 0.985 }}
                  transition={{ duration: 0.18, ease: MOTION_EASE }}
                  className="glass-popover fixed inset-x-3 top-36 sm:inset-x-auto sm:left-4 sm:top-36 lg:absolute lg:top-auto lg:left-0 lg:mt-2.5 lg:w-96 rounded-2xl p-5 z-50 space-y-5 text-base max-h-[75dvh] overflow-y-auto"
                >
                  <div className="flex items-center justify-between border-b border-[#0B1220]/12 pb-3">
                    <span className="font-display text-lg font-semibold text-[#0B1220]">
                      Earth view settings
                    </span>
                    <Button size="sm" variant="ghost" onClick={() => setViewMenuOpen(false)} aria-label="Close view settings" className="px-2.5">
                      <X className="h-4 w-4" aria-hidden="true" />
                    </Button>
                  </div>

                  {/* Category filters shown once */}
                  <div className="space-y-2">
                    <div className="text-sm font-medium text-[#3B4558]">Object categories</div>
                    <div className="grid grid-cols-3 gap-2" role="group" aria-label="Category visibility">
                      {CATEGORY_CONTROLS.map((cat) => {
                        const visible = categoryVisibility[cat.key];
                        return (
                          <button
                            key={cat.key}
                            type="button"
                            aria-pressed={visible}
                            onClick={() => toggleCategory(cat.key)}
                            className={cn(
                              'glass-control-item min-h-12 h-12 rounded-[14px] border px-3 text-sm font-medium cursor-pointer flex items-center justify-center gap-1.5',
                              visible
                                ? 'glass-active-pill text-[#0B1220] font-semibold'
                                : 'border-[#0B1220]/20 bg-[#FFFFFF] text-[#3B4558] hover:text-[#0B1220]',
                            )}
                          >
                            <span className={cat.colorClass} aria-hidden="true">
                              {cat.glyph}
                            </span>
                            <span>{cat.label}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <div className="space-y-2">
                    <div className="text-sm font-medium text-[#3B4558]">Overlay layers</div>
                    <div className="grid grid-cols-2 gap-2">
                      <Button
                        size="sm"
                        variant={showLabels ? 'activeGlass' : 'default'}
                        onClick={() => setShowLabels(!showLabels)}
                        aria-pressed={showLabels}
                      >
                        <Tag className="h-4 w-4" aria-hidden="true" />
                        <span>Labels</span>
                      </Button>
                      <Button
                        size="sm"
                        variant={showTrajectory ? 'activeGlass' : 'default'}
                        onClick={() => setShowTrajectory(!showTrajectory)}
                        aria-pressed={showTrajectory}
                      >
                        <Route className="h-4 w-4" aria-hidden="true" />
                        <span>Orbit path</span>
                      </Button>
                      <Button
                        size="sm"
                        variant={showNadirTracks ? 'activeGlass' : 'default'}
                        onClick={() => setShowNadirTracks(!showNadirTracks)}
                        aria-pressed={showNadirTracks}
                      >
                        <Crosshair className="h-4 w-4" aria-hidden="true" />
                        <span>Nadir beam</span>
                      </Button>
                      <Button
                        size="sm"
                        variant={globeLighting ? 'activeGlass' : 'default'}
                        onClick={() => setGlobeLighting(!globeLighting)}
                        aria-pressed={globeLighting}
                      >
                        <Sun className="h-4 w-4" aria-hidden="true" />
                        <span>Sunlight</span>
                      </Button>
                    </div>
                  </div>

                  <div className="space-y-2">
                    <div className="text-sm font-medium text-[#3B4558]">Camera angle</div>
                    <div role="group" aria-label="Camera viewpoint presets" className="grid grid-cols-3 gap-1.5 rounded-2xl border border-[#0B1220]/14 bg-[#FFFFFF] p-1">
                      {VIEW_PRESETS.map((preset) => (
                        <button
                          key={preset.key}
                          type="button"
                          aria-pressed={cameraPreset === preset.key}
                          onClick={() => selectCameraPreset(preset.key)}
                          className={cn(
                            'glass-control-item min-h-12 h-12 px-2 text-sm rounded-[14px] cursor-pointer',
                            cameraPreset === preset.key
                              ? 'glass-active-pill text-[#0B1220] font-semibold'
                              : 'text-[#3B4558] hover:text-[#0B1220]',
                          )}
                        >
                          {preset.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="space-y-2">
                    <label htmlFor="earth-style" className="block text-sm font-medium text-[#3B4558]">
                      Map imagery layer
                    </label>
                    <Select
                      id="earth-style"
                      value={globeStyle}
                      onChange={(e) => setGlobeStyle(e.target.value as GlobeImageryStyle)}
                      className="w-full"
                    >
                      <option value="satellite">Blue Marble Daylight</option>
                      <option value="tactical">Minimal Daylight chart</option>
                      <option value="offline">Natural Earth II</option>
                    </Select>
                  </div>

                  <div className="grid grid-cols-2 gap-2 border-t border-[#0B1220]/12 pt-4">
                    <Button
                      size="sm"
                      variant="default"
                      disabled={selectedNoradId === null}
                      title={selectedNoradId === null ? 'Select an object in the catalog or on the globe first' : 'Focus camera on selected object'}
                      onClick={() => {
                        triggerFlyTo();
                        setRightPanelOpen(true);
                        setViewMenuOpen(false);
                      }}
                    >
                      <Crosshair className="h-4 w-4" aria-hidden="true" />
                      <span>Focus selected</span>
                    </Button>
                    <Button
                      size="sm"
                      variant="default"
                      onClick={() => {
                        triggerCameraReset();
                        setViewMenuOpen(false);
                      }}
                    >
                      <RotateCcw className="h-4 w-4" aria-hidden="true" />
                      <span>Reset globe view</span>
                    </Button>
                  </div>
                </motion.div>
              ) : null}
            </AnimatePresence>
          </div>
        </div>

        <CatalogSidebar
          summary={props.summary}
          satellites={props.satellites}
          positionsByNorad={props.positionsByNorad}
          selectedLimitCount={props.selectedLimitCount}
          totalAvailableForPropagation={props.totalAvailableForPropagation}
          successfulPropagationCount={props.successfulPropagationCount}
          failedPropagationCount={props.failedPropagationCount}
          warnings={props.warnings}
          searchInputRef={props.searchInputRef}
          isLoading={props.satellitesLoading}
          hasError={props.satellitesError}
          widthPx={leftWidthPx}
          onWidthChange={setLeftWidthPx}
          mobileSheetOpen={mobileSheet === 'catalog'}
          onCloseMobileSheet={() => setMobileSheet('none')}
        />

        <TelemetrySidebar
          selectedRecord={props.selectedRecord}
          batchPosition={props.selectedBatchPos}
          singlePosition={props.singlePosition}
          singlePositionError={props.singlePositionError}
          trajectory={props.trajectory}
          trajectoryLoading={props.trajectoryLoading}
          trajectoryError={props.trajectoryError}
          widthPx={rightWidthPx}
          onWidthChange={setRightWidthPx}
          mobileSheetOpen={mobileSheet === 'telemetry'}
          onCloseMobileSheet={() => {
            setMobileSheet('none');
            setRightPanelOpen(false);
          }}
        />

        {selectedNoradId !== null ? <ClockControlsBar offlineMode={props.offlineMode} /> : null}
      </div>
    </div>
  );
}
