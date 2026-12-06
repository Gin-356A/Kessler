import { useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import { Globe2, Pause, Play, ShieldAlert, SkipForward } from 'lucide-react';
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
  const { setActiveTab, setLandingTargetProgress } = useMissionControl();
  const prefersReduced = useReducedMotion();
  const storyRef = useRef<HTMLDivElement | null>(null);
  const progressFillRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const activeScreenRef = useRef<number>(0);

  const [activeScreen, setActiveScreen] = useState(0);
  const [stillMode, setStillMode] = useState(false);
  const [videoPlaying, setVideoPlaying] = useState(!prefersReduced);
  const [videoAvailable, setVideoAvailable] = useState(true);
  const [videoDuration, setVideoDuration] = useState(DEFAULT_VIDEO_DURATION_S);
  const [momentIndex, setMomentIndex] = useState(0);
  const [videoSkipped, setVideoSkipped] = useState(false);

  const webglAvailable = useMemo(() => {
    if (typeof document === 'undefined') return false;
    try {
      const c = document.createElement('canvas');
      return Boolean(c.getContext('webgl2') || c.getContext('webgl'));
    } catch {
      return false;
    }
  }, []);

  const isSmallScreen = typeof window !== 'undefined' && window.innerWidth < 768;
  const useStaticVersion = Boolean(prefersReduced || !webglAvailable || stillMode || isSmallScreen);
  const showStaticStatementList = Boolean(prefersReduced || !videoPlaying || !videoAvailable || videoSkipped);

  // Sync scroll progress cleanly across the 7 Daylight scroll scenes (0..6)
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

      if (progressFillRef.current) {
        progressFillRef.current.style.transform = `scaleX(${raw.toFixed(4)})`;
      }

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

  // Fallback timer advance when headless / muted video is active so timed statements progress seamlessly even before video frames tick
  useEffect(() => {
    if (showStaticStatementList || videoPlaying === false) return undefined;
    const stepMs = Math.max(2500, (videoDuration / 3) * 1000);
    const id = window.setInterval(() => {
      const v = videoRef.current;
      if (v && Number.isFinite(v.duration) && v.duration > 0 && !v.paused) {
        const frac = v.currentTime / v.duration;
        setMomentIndex(frac < 1 / 3 ? 0 : frac < 2 / 3 ? 1 : 2);
      } else {
        setMomentIndex((prev) => (prev < 2 ? prev + 1 : 2));
      }
    }, Math.min(stepMs, 500));
    return () => window.clearInterval(id);
  }, [showStaticStatementList, videoPlaying, videoDuration]);

  const toggleIntroVideo = () => {
    const next = !videoPlaying;
    setVideoPlaying(next);
    const v = videoRef.current;
    if (!v) return;
    if (next) {
      setVideoSkipped(false);
      v.play().catch(() => {
        // Offline / browser autoplay policy fallback
      });
    } else {
      v.pause();
    }
  };

  const enterOrbitalPicture = () => {
    setActiveTab('earth-orbit');
    window.scrollTo({ top: 0, behavior: 'auto' });
  };

  const scrollToScreen = (idx: number) => {
    const targetEl = document.getElementById(`landing-screen-${idx}`);
    targetEl?.scrollIntoView({ behavior: prefersReduced ? 'auto' : 'smooth' });
  };

  const hasCatalogData = summary !== undefined || satellites.length > 0;
  const totalTracked = summary?.total_tracked ?? satellites.length;

  return (
    <div id="main-workspace" className="relative flex-1 bg-transparent text-[#0B1220]">
      {/* Persistent Daylight Cesium Earth (with dark film faded into pure white above scroll scenes) */}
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

      {/* Floating Minimal Header Navigation & Step Progress Dots */}
      <div className="pointer-events-none fixed inset-x-0 top-0 z-40 px-4 sm:px-8 pt-4">
        <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-3">
          <div className="glass-nav pointer-events-auto relative overflow-hidden inline-flex items-center gap-4 rounded-2xl px-4 py-2 text-base">
            <div
              ref={progressFillRef}
              aria-hidden="true"
              className="pointer-events-none absolute inset-x-0 bottom-0 h-[2px] origin-left bg-[#0B1220] will-change-transform"
              style={{ transform: 'scaleX(0)' }}
            />
            <span className="font-display text-lg font-semibold text-[#0B1220]">Kessler</span>
            <nav aria-label="Introduction progress" className="hidden md:flex items-center gap-2">
              {[0, 1, 2, 3, 4, 5, 6].map((step) => (
                <button
                  key={step}
                  type="button"
                  onClick={() => scrollToScreen(step)}
                  aria-label={`Jump to scene ${step + 1}`}
                  aria-current={activeScreen === step ? 'step' : undefined}
                  className={cn(
                    'h-2.5 rounded-full transition-all cursor-pointer',
                    activeScreen === step ? 'w-8 bg-[#0B1220]' : 'w-2.5 bg-[#0B1220]/25 hover:bg-[#0B1220]/55',
                  )}
                />
              ))}
            </nav>
          </div>

          <div className="pointer-events-auto flex items-center gap-2.5">
            {webglAvailable && !prefersReduced && !isSmallScreen ? (
              <Button
                size="sm"
                variant="glass"
                onClick={() => setStillMode((v) => !v)}
                className="rounded-xl shadow-sm"
              >
                {stillMode ? (
                  <>
                    <Play className="h-4 w-4 text-[#0B1220]" aria-hidden="true" />
                    <span>3D scene</span>
                  </>
                ) : (
                  <>
                    <Pause className="h-4 w-4 text-[#3B4558]" aria-hidden="true" />
                    <span>Still view</span>
                  </>
                )}
              </Button>
            ) : null}
            <Button
              size="md"
              variant="ink"
              onClick={enterOrbitalPicture}
              className="rounded-xl shadow-sm"
            >
              <span>Skip to app</span>
            </Button>
          </div>
        </div>
      </div>

      {/* Part 1: Fullscreen Opening Video Stage fading cleanly into pure white */}
      <section
        id="landing-video-stage"
        aria-label="Orbital congestion introduction video"
        className="relative z-20 min-h-[100dvh] w-full flex flex-col justify-between bg-[#0B1220] overflow-hidden"
      >
        <div aria-hidden="true" className="absolute inset-0 bg-[#0B1220]">
          {videoAvailable ? (
            <video
              ref={videoRef}
              autoPlay={!prefersReduced}
              muted
              playsInline
              preload="auto"
              poster="/media/all_trackable_poster.jpg"
              onLoadedMetadata={(e) => {
                const d = e.currentTarget.duration;
                if (Number.isFinite(d) && d > 0) setVideoDuration(d);
              }}
              onTimeUpdate={(e) => {
                const v = e.currentTarget;
                const d = Number.isFinite(v.duration) && v.duration > 0 ? v.duration : videoDuration;
                const frac = Math.min(1, Math.max(0, v.currentTime / d));
                setMomentIndex(frac < 1 / 3 ? 0 : frac < 2 / 3 ? 1 : 2);
              }}
              onEnded={() => scrollToScreen(0)}
              onError={() => setVideoAvailable(false)}
              className={cn(
                'h-full w-full object-cover opacity-90 transition-opacity duration-700',
                !videoPlaying && 'opacity-50',
              )}
            >
              <source src="/media/all_trackable_1080p60.mp4" type="video/mp4" />
            </video>
          ) : (
            <img
              src="/media/all_trackable_poster.jpg"
              alt=""
              className="h-full w-full object-cover opacity-90"
            />
          )}
          {/* Subtle scrim only where white text sits; smooth fade into pure Daylight #FFFFFF bottom edge */}
          <div className="absolute inset-x-0 top-0 h-40 bg-gradient-to-b from-[#0B1220]/55 to-transparent" />
          <div className="absolute inset-x-0 bottom-0 h-[55%] bg-gradient-to-b from-transparent via-[#0B1220]/65 to-[#FFFFFF]" />
        </div>

        {/* Accessible screen reader script always present */}
        <ol className="visually-hidden">
          {VIDEO_MOMENTS.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ol>

        <div className="relative z-10 flex-1 flex flex-col justify-end mx-auto w-full max-w-[1440px] px-6 sm:px-10 md:px-16 pb-20 pt-32 space-y-10">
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
                <AnimatePresence mode="wait">
                  <motion.h1
                    key={momentIndex}
                    initial={prefersReduced ? false : { opacity: 0, y: 12 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={prefersReduced ? undefined : { opacity: 0, y: -8 }}
                    transition={{ duration: 0.52, ease: MOTION_EASE }}
                    className="font-display text-[28px] sm:text-[42px] lg:text-[50px] font-semibold tracking-tight leading-[1.08] text-[#FFFFFF]"
                  >
                    {VIDEO_MOMENTS[momentIndex]}
                  </motion.h1>
                </AnimatePresence>
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-3">
              <Button
                size="md"
                variant="white"
                onClick={() => {
                  setVideoSkipped(true);
                  scrollToScreen(0);
                }}
              >
                <SkipForward className="h-4 w-4" aria-hidden="true" />
                <span>Skip video</span>
              </Button>
              <Button size="md" variant="glass" onClick={toggleIntroVideo}>
                {videoPlaying ? <Pause className="h-4 w-4" aria-hidden="true" /> : <Play className="h-4 w-4" aria-hidden="true" />}
                <span>{videoPlaying ? 'Pause video' : 'Play video'}</span>
              </Button>
            </div>

            <span className="rounded-lg bg-[#0B1220]/55 px-3 py-1.5 text-sm text-[#FFFFFF]/90">
              Video: NASA&apos;s Scientific Visualization Studio
            </span>
          </div>
        </div>
      </section>

      {/* Part 2: Scroll Narrative Stages Over Daylight Cesium Earth (Screens 0..6) */}
      <div ref={storyRef} className="relative z-10">
        {/* Scene 0: Historical Collision Approach (non-duplicative of video) */}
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
                onClick={enterOrbitalPicture}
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
