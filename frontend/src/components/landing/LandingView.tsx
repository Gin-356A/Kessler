import { useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, MotionConfigContext, motion, useReducedMotion } from 'framer-motion';
import { Globe2, ShieldAlert } from 'lucide-react';
import { CesiumGlobe } from '@/components/globe/CesiumGlobe';
import { GlobeErrorBoundary } from '@/components/globe/GlobeErrorBoundary';
import { MOTION_EASE } from '@/components/ui/motion';
import { Button } from '@/components/ui/primitives';
import { DAYLIGHT } from '@/lib/airglow';
import { cn } from '@/lib/utils';
import { useMissionControl } from '@/state/missionControlContext';
import type {
  OrbitalPosition,
  SatelliteRecord,
  SatelliteSummaryResponse,
} from '@/types/api';

const VIDEO_MOMENTS = [
  'Thousands of objects circle the Earth at more than 7 kilometres a second.',
  'Some are satellites. Many are debris.',
  'One collision can make more.',
] as const;

const LANDING_MARGIN = 'px-4 md:px-6 lg:px-12';
const DEFAULT_VIDEO_DURATION_S = 18.37;

function StaticOrbitalBackdrop({ activeScreen }: { activeScreen: number }) {
  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-0 overflow-hidden bg-[#FFFFFF]"
    >
      <svg
        viewBox="0 0 1200 800"
        className="h-full w-full"
        preserveAspectRatio="xMidYMid slice"
      >
        <defs>
          <radialGradient id="daylightLandingEarth" cx="50%" cy="62%" r="48%">
            <stop offset="0%" stopColor="rgba(220, 230, 242, 0.72)" />
            <stop offset="68%" stopColor="rgba(47, 75, 192, 0.08)" />
            <stop offset="100%" stopColor="rgba(255, 255, 255, 0)" />
          </radialGradient>
        </defs>
        <circle cx="600" cy="540" r="350" fill="url(#daylightLandingEarth)" />
        <ellipse
          cx="600"
          cy="440"
          rx="470"
          ry="165"
          transform="rotate(-16 600 440)"
          fill="none"
          stroke={DAYLIGHT.cobalt}
          strokeOpacity={activeScreen <= 1 ? 0.52 : 0.24}
          strokeWidth="1.6"
        />
        <ellipse
          cx="600"
          cy="440"
          rx="440"
          ry="190"
          transform="rotate(24 600 440)"
          fill="none"
          stroke={DAYLIGHT.debris}
          strokeOpacity={activeScreen >= 1 ? 0.5 : 0.22}
          strokeWidth="1.6"
          strokeDasharray={activeScreen === 1 ? '4 8' : undefined}
        />
        {activeScreen >= 3 ? (
          <ellipse
            cx="600"
            cy="435"
            rx="510"
            ry="220"
            transform="rotate(6 600 435)"
            fill="none"
            stroke={activeScreen >= 5 ? DAYLIGHT.primaryAction : DAYLIGHT.text}
            strokeOpacity="0.45"
            strokeWidth="1.8"
          />
        ) : null}
        <circle
          cx="600"
          cy="325"
          r="5"
          fill={activeScreen === 0 ? DAYLIGHT.critical : DAYLIGHT.gold}
        />
      </svg>
    </div>
  );
}

export function LandingView({
  summary,
  satellites,
  positions,
  offlineMode,
  renderGlobe = true,
  onLandingProgressChange,
}: {
  summary: SatelliteSummaryResponse | undefined;
  satellites: readonly SatelliteRecord[];
  positions: readonly OrbitalPosition[];
  positionsByNorad?: ReadonlyMap<number, OrbitalPosition>;
  offlineMode: boolean;
  renderGlobe?: boolean;
  onLandingProgressChange?: (progress: number) => void;
}) {
  const { setActiveTab, setLandingTargetProgress, landingStillMode } = useMissionControl();
  const fmReduced = useReducedMotion();
  const motionCfg = useContext(MotionConfigContext);
  const mediaReduced =
    typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      ? window.matchMedia('(prefers-reduced-motion: reduce)').matches
      : false;
  const prefersReduced = Boolean(fmReduced || mediaReduced || motionCfg?.reducedMotion === 'always');

  const storyRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const activeScreenRef = useRef<number>(0);

  const [activeScreen, setActiveScreen] = useState(0);
  const [videoAvailable, setVideoAvailable] = useState(true);
  const [momentIndex, setMomentIndex] = useState(0);

  const webglAvailable = useMemo(() => {
    if (typeof document === 'undefined') return false;
    try {
      const c = document.createElement('canvas');
      return Boolean(c.getContext('webgl2') || c.getContext('webgl'));
    } catch {
      return false;
    }
  }, []);

  const isSlowDevice = useMemo(() => {
    if (typeof navigator === 'undefined') return false;
    const nav = navigator as Navigator & {
      deviceMemory?: number;
      connection?: { saveData?: boolean; effectiveType?: string };
    };
    if (nav.connection?.saveData) return true;
    if (nav.connection?.effectiveType === '2g' || nav.connection?.effectiveType === 'slow-2g') return true;
    if (typeof nav.hardwareConcurrency === 'number' && nav.hardwareConcurrency <= 2) return true;
    if (typeof nav.deviceMemory === 'number' && nav.deviceMemory <= 2) return true;
    return false;
  }, []);

  const isSmallScreen = typeof window !== 'undefined' && window.innerWidth < 768;
  const useStaticVersion = Boolean(prefersReduced || !webglAvailable || landingStillMode || isSlowDevice || isSmallScreen);
  const showStaticStatementList = Boolean(prefersReduced || landingStillMode || !videoAvailable);

  const navigateToApp = useCallback(() => {
    setActiveTab('earth-orbit');
    window.scrollTo({ top: 0, behavior: 'auto' });
  }, [setActiveTab]);

  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    if (prefersReduced || landingStillMode) {
      v.pause();
    } else if (videoAvailable && v.paused) {
      const playPromise = v.play() as Promise<void> | undefined;
      playPromise?.catch(() => {
        // Fallback smoothly if browser policy defers playback
      });
    }
  }, [prefersReduced, landingStillMode, videoAvailable]);

  // Drive the 3D globe scroll animation across the 7 narrative scenes without any progress UI
  useEffect(() => {
    if (typeof window === 'undefined') return undefined;

    let rafId = 0;

    const updateProgress = () => {
      rafId = 0;
      const el = storyRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const scrollable = Math.max(1, el.offsetHeight - window.innerHeight);
      const raw = Math.min(1, Math.max(0, -rect.top / scrollable));

      setLandingTargetProgress(raw);
      onLandingProgressChange?.(raw);

      const nextScreen =
        raw < 0.14
          ? 0
          : raw < 0.30
            ? 1
            : raw < 0.47
              ? 2
              : raw < 0.63
                ? 3
                : raw < 0.78
                  ? 4
                  : raw < 0.91
                    ? 5
                    : 6;

      if (nextScreen !== activeScreenRef.current) {
        activeScreenRef.current = nextScreen;
        setActiveScreen(nextScreen);
      }
    };

    const scheduleUpdate = () => {
      if (rafId !== 0) return;
      rafId = window.requestAnimationFrame(updateProgress);
    };

    updateProgress();
    window.addEventListener('scroll', scheduleUpdate, { passive: true });
    window.addEventListener('resize', scheduleUpdate, { passive: true });
    return () => {
      if (rafId !== 0) {
        window.cancelAnimationFrame(rafId);
      }
      window.removeEventListener('scroll', scheduleUpdate);
      window.removeEventListener('resize', scheduleUpdate);
    };
  }, [onLandingProgressChange, setLandingTargetProgress]);

  const hasCatalogData = summary !== undefined || satellites.length > 0;
  const totalTracked = summary?.total_tracked ?? satellites.length;

  return (
    <div id="main-workspace" className="relative flex-1 bg-transparent text-[#0B1220]">
      {/* Persistent Daylight Cesium Earth */}
      {useStaticVersion ? (
        <StaticOrbitalBackdrop activeScreen={activeScreen} />
      ) : renderGlobe ? (
        <div className="pointer-events-none fixed inset-0 z-0 will-change-transform">
          <GlobeErrorBoundary>
            <CesiumGlobe
              viewVariant="landing"
              positions={positions}
            />
          </GlobeErrorBoundary>
        </div>
      ) : null}

      {/* Part 1: Uninterrupted Video Stage starting cleanly below TopNavBar */}
      <section
        id="landing-video-stage"
        aria-label="Orbital congestion introduction video"
        className="relative z-20 min-h-[calc(100dvh-84px)] w-full flex flex-col justify-end bg-[#000000] overflow-hidden"
      >
        <div aria-hidden="true" className="absolute inset-0 bg-[#000000]">
          {videoAvailable && !prefersReduced && !landingStillMode ? (
            <video
              ref={videoRef}
              autoPlay
              loop
              muted
              playsInline
              preload="auto"
              poster="/media/all_trackable_poster.jpg"
              onTimeUpdate={(e) => {
                const v = e.currentTarget;
                const d = Number.isFinite(v.duration) && v.duration > 0 ? v.duration : DEFAULT_VIDEO_DURATION_S;
                const frac = Math.min(1, Math.max(0, (v.currentTime % d) / d));
                const next = frac < 1 / 3 ? 0 : frac < 2 / 3 ? 1 : 2;
                setMomentIndex((prev) => (prev === next ? prev : next));
              }}
              onError={() => setVideoAvailable(false)}
              className="block h-full w-full object-cover object-center opacity-95"
            >
              <source src="/media/all_trackable_1080p60.mp4" type="video/mp4" />
            </video>
          ) : (
            <img
              src="/media/all_trackable_poster.jpg"
              alt=""
              className="block h-full w-full object-cover object-center opacity-90"
            />
          )}

          {/* Dark bottom gradient for crisp headline contrast */}
          <div className="pointer-events-none absolute inset-x-0 bottom-0 h-[45%] bg-[linear-gradient(to_top,rgba(0,0,0,0.85),transparent)]" />
        </div>

        {/* Accessible screen-reader script */}
        <ol className="visually-hidden">
          {VIDEO_MOMENTS.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ol>

        {/* Bottom-left headline overlay */}
        <div className={cn('relative z-10 w-full pb-10 md:pb-12 pt-16', LANDING_MARGIN)}>
          <div className="max-w-4xl">
            {showStaticStatementList ? (
              <ol className="space-y-4">
                {VIDEO_MOMENTS.map((line, i) => (
                  <li
                    key={line}
                    className={cn(
                      'font-display font-semibold tracking-tight leading-[1.12] text-[#FFFFFF]',
                      i === 0 ? 'text-[28px] sm:text-[40px] lg:text-[44px]' : 'text-[22px] sm:text-[28px] lg:text-[32px] text-[#FFFFFF]/90',
                    )}
                  >
                    {line}
                  </li>
                ))}
              </ol>
            ) : (
              <div className="min-h-[120px] sm:min-h-[140px] flex items-end">
                <AnimatePresence mode="wait" initial={false}>
                  <motion.h1
                    key={momentIndex}
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -6 }}
                    transition={{ duration: 0.24, ease: MOTION_EASE }}
                    className="font-display text-[28px] sm:text-[42px] lg:text-[50px] font-semibold tracking-tight leading-[1.08] text-[#FFFFFF]"
                  >
                    {VIDEO_MOMENTS[momentIndex]}
                  </motion.h1>
                </AnimatePresence>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Part 2: Scroll Narrative Stages Over Daylight Cesium Earth */}
      <div ref={storyRef} className="relative z-10">
        {/* Scene 0: Historical Collision Approach */}
        <section
          id="landing-screen-0"
          className="min-h-[90dvh] flex items-center px-6 sm:px-10 md:px-16 py-24"
        >
          <div className="mx-auto w-full max-w-[1440px]">
            <div
              className={cn(
                'glass-panel max-w-xl rounded-2xl p-7 sm:p-9 space-y-4 transition-[transform,opacity] duration-500 ease-[cubic-bezier(0.22,1,0.36,1)]',
                activeScreen === 0 ? 'opacity-100 translate-y-0' : 'opacity-75 translate-y-2',
              )}
            >
              <span className="inline-flex items-center rounded-full border border-[#946200]/30 bg-[#FEF7E6] px-3.5 py-1 text-sm font-medium text-[#946200]">
                Illustration
              </span>
              <h2 className="font-display text-3xl sm:text-5xl font-semibold tracking-tight leading-[1.06] text-[#0B1220]">
                10 February 2009.
              </h2>
              <p className="text-base leading-relaxed text-[#3B4558]">
                Iridium 33 and Cosmos 2251 approach each other above northern Siberia at 11.7 kilometres a second.
              </p>
            </div>
          </div>
        </section>

        {/* Scene 1: Break-up & Kessler Syndrome */}
        <section
          id="landing-screen-1"
          className="min-h-[90dvh] flex items-center px-6 sm:px-10 md:px-16 py-24"
        >
          <div className="mx-auto w-full max-w-[1440px] flex justify-end">
            <div
              className={cn(
                'glass-panel max-w-xl rounded-2xl p-7 sm:p-9 space-y-4 transition-[transform,opacity] duration-500 ease-[cubic-bezier(0.22,1,0.36,1)]',
                activeScreen === 1 ? 'opacity-100 translate-y-0' : 'opacity-75 translate-y-2',
              )}
            >
              <span className="inline-flex items-center gap-2 rounded-full border border-[#C2410C]/30 bg-[#FFF4ED] px-3.5 py-1 text-sm font-medium text-[#C2410C]">
                <ShieldAlert className="h-4 w-4" aria-hidden="true" />
                <span>Illustration</span>
              </span>
              <h2 className="font-display text-3xl sm:text-5xl font-semibold tracking-tight leading-[1.06] text-[#0B1220]">
                Every fragment became another object to avoid.
              </h2>
              <p className="text-base leading-relaxed text-[#3B4558]">
                In the Kessler syndrome, each collision creates long-lived debris that multiplies future risk across shared orbital shells.
              </p>
            </div>
          </div>
        </section>

        {/* Scene 2: Live Tracked Catalog */}
        <section
          id="landing-screen-2"
          className="min-h-[90dvh] flex items-center px-6 sm:px-10 md:px-16 py-24"
        >
          <div className="mx-auto w-full max-w-[1440px]">
            <div
              className={cn(
                'glass-panel max-w-xl rounded-2xl p-7 sm:p-9 space-y-5 transition-[transform,opacity] duration-500 ease-[cubic-bezier(0.22,1,0.36,1)]',
                activeScreen === 2 ? 'opacity-100 translate-y-0' : 'opacity-75 translate-y-2',
              )}
            >
              <span className="inline-flex items-center rounded-full border border-[#2F4BC0]/30 bg-[#EEF2FF] px-3.5 py-1 text-sm font-medium text-[#2F4BC0]">
                {offlineMode
                  ? 'Offline public snapshot'
                  : summary?.data_source_status === 'live'
                    ? 'Live CelesTrak catalog'
                    : summary?.data_source_status === 'persisted' || summary?.data_source_status === 'stale'
                      ? 'Cached CelesTrak catalog'
                      : 'CelesTrak public catalog'}
              </span>
              <h2 className="font-display text-3xl sm:text-5xl font-semibold tracking-tight leading-[1.06] text-[#0B1220] tabular-nums">
                {hasCatalogData
                  ? `Kessler tracks ${totalTracked} of them.`
                  : 'Kessler tracks them from public orbital data.'}
              </h2>
              {hasCatalogData ? (
                <dl className="grid grid-cols-3 gap-4 border-t border-[#0B1220]/12 pt-4 text-sm tabular-nums">
                  <div>
                    <dt className="text-[#3B4558]">ISS</dt>
                    <dd className="mt-1 font-display text-xl font-semibold text-[#946200]">
                      {summary?.iss_count ?? satellites.filter((s) => s.category === 'iss').length}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[#3B4558]">Starlink</dt>
                    <dd className="mt-1 font-display text-xl font-semibold text-[#2F4BC0]">
                      {summary?.starlink_count ?? satellites.filter((s) => s.category === 'starlink').length}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[#3B4558]">Debris</dt>
                    <dd className="mt-1 font-display text-xl font-semibold text-[#C2410C]">
                      {summary?.debris_count ?? satellites.filter((s) => s.category === 'debris').length}
                    </dd>
                  </div>
                </dl>
              ) : null}
            </div>
          </div>
        </section>

        {/* Scene 3: Predicts Close Approaches */}
        <section
          id="landing-screen-3"
          className="min-h-[82dvh] flex items-center px-6 sm:px-10 md:px-16 py-24"
        >
          <div className="mx-auto w-full max-w-[1440px] flex justify-end">
            <div
              className={cn(
                'glass-panel max-w-xl rounded-2xl p-7 sm:p-9 space-y-4 transition-[transform,opacity] duration-500 ease-[cubic-bezier(0.22,1,0.36,1)]',
                activeScreen === 3 ? 'opacity-100 translate-y-0' : 'opacity-75 translate-y-2',
              )}
            >
              <h2 className="font-display text-3xl sm:text-4xl font-semibold tracking-tight text-[#0B1220]">
                Predicts close approaches
              </h2>
              <p className="text-base leading-relaxed text-[#3B4558]">
                Screens SGP4 trajectories across 72 hours to isolate orbital crossings below your chosen miss-distance threshold.
              </p>
            </div>
          </div>
        </section>

        {/* Scene 4: Ranks the Risk */}
        <section
          id="landing-screen-4"
          className="min-h-[82dvh] flex items-center px-6 sm:px-10 md:px-16 py-24"
        >
          <div className="mx-auto w-full max-w-[1440px]">
            <div
              className={cn(
                'glass-panel max-w-xl rounded-2xl p-7 sm:p-9 space-y-4 transition-[transform,opacity] duration-500 ease-[cubic-bezier(0.22,1,0.36,1)]',
                activeScreen === 4 ? 'opacity-100 translate-y-0' : 'opacity-75 translate-y-2',
              )}
            >
              <h2 className="font-display text-3xl sm:text-4xl font-semibold tracking-tight text-[#0B1220]">
                Ranks the risk
              </h2>
              <p className="text-base leading-relaxed text-[#3B4558]">
                Scores every crossing using heuristic separation, timing urgency, and closing speed while keeping Probability of Collision disclosures explicit.
              </p>
            </div>
          </div>
        </section>

        {/* Scene 5: Tests Ways to Avoid Them */}
        <section
          id="landing-screen-5"
          className="min-h-[82dvh] flex items-center px-6 sm:px-10 md:px-16 py-24"
        >
          <div className="mx-auto w-full max-w-[1440px] flex justify-end">
            <div
              className={cn(
                'glass-panel max-w-xl rounded-2xl p-7 sm:p-9 space-y-4 transition-[transform,opacity] duration-500 ease-[cubic-bezier(0.22,1,0.36,1)]',
                activeScreen === 5 ? 'opacity-100 translate-y-0' : 'opacity-75 translate-y-2',
              )}
            >
              <span className="inline-flex items-center rounded-full border border-[#0B7A5C]/30 bg-[#ECFDF5] px-3.5 py-1 text-sm font-medium text-[#0B7A5C]">
                Hypothetical
              </span>
              <h2 className="font-display text-3xl sm:text-4xl font-semibold tracking-tight text-[#0B1220]">
                Tests ways to avoid them
              </h2>
              <p className="text-base leading-relaxed text-[#3B4558]">
                Propagates DOP853 impulses under J2 gravity and screens secondary catalog traffic before selecting any candidate burn.
              </p>
            </div>
          </div>
        </section>

        {/* Scene 6: Entry Into Orbital Picture */}
        <section
          id="landing-screen-6"
          className="min-h-[90dvh] flex items-center justify-center px-6 sm:px-10 md:px-16 py-24"
        >
          <div
            className={cn(
              'glass-popover max-w-xl w-full rounded-2xl p-8 sm:p-10 text-center space-y-6 transition-[transform,opacity] duration-500 ease-[cubic-bezier(0.22,1,0.36,1)]',
              activeScreen === 6 ? 'opacity-100 translate-y-0' : 'opacity-80 translate-y-2',
            )}
          >
            <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl border border-[#0B1220]/14 bg-[#FFFFFF] text-[#0B1220]">
              <Globe2 className="h-6 w-6" aria-hidden="true" />
            </div>
            <h2 className="font-display text-3xl sm:text-5xl font-semibold tracking-tight text-[#0B1220]">
              See the sky as it is.
            </h2>
            <div className="space-y-3 flex flex-col items-center">
              <Button
                size="lg"
                variant="primary"
                onClick={navigateToApp}
                className="rounded-xl px-8"
              >
                <span>Enter orbital picture</span>
              </Button>
              <p className="text-sm text-[#3B4558]">
                Preliminary screening from public data. Not certified for operations.
              </p>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
