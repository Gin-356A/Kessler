import { useEffect, useRef, useState } from 'react';
import type { HTMLAttributes } from 'react';

export const MOTION_DURATION_FAST = 0.16;
export const MOTION_DURATION_PANEL = 0.28;
export const MOTION_EASE = [0.22, 1, 0.36, 1] as const;

export function DropReveal({
  children,
  className,
  ...props
}: HTMLAttributes<HTMLDivElement> & { delay?: number; distance?: number }) {
  return (
    <div className={className} {...props}>
      {children}
    </div>
  );
}

export function MaterializeBlock({
  children,
  className,
  ...props
}: HTMLAttributes<HTMLDivElement> & { delay?: number; onScroll?: boolean; yOffset?: number }) {
  return (
    <div className={className} {...props}>
      {children}
    </div>
  );
}

/**
 * Monitors frame pacing during interaction and toggles data-low-fps="true"
 * so heavy backdrop-filter blur drops automatically if frame rate stalls.
 */
export function useLowFpsGuard() {
  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.requestAnimationFrame === 'undefined') {
      return undefined;
    }
    let rafId = 0;
    let last = performance.now();
    let slowFrames = 0;
    let fastFrames = 0;

    const sample = (now: number) => {
      const dt = now - last;
      last = now;
      if (dt > 48 && dt < 500) {
        slowFrames += 1;
        fastFrames = 0;
        if (slowFrames >= 8) {
          document.documentElement.setAttribute('data-low-fps', 'true');
        }
      } else if (dt <= 34) {
        fastFrames += 1;
        if (fastFrames >= 24) {
          slowFrames = 0;
          document.documentElement.removeAttribute('data-low-fps');
        }
      }
      rafId = window.requestAnimationFrame(sample);
    };

    rafId = window.requestAnimationFrame(sample);
    return () => {
      window.cancelAnimationFrame(rafId);
      document.documentElement.removeAttribute('data-low-fps');
    };
  }, []);
}

/**
 * Smoothly interpolates numeric telemetry readouts while honoring prefers-reduced-motion.
 */
export function AnimatedCounter({
  value,
  decimals = 0,
  prefix = '',
  suffix = '',
}: {
  value: number;
  decimals?: number;
  prefix?: string;
  suffix?: string;
}) {
  const [display, setDisplay] = useState(value);
  const prevRef = useRef(value);

  useEffect(() => {
    const startVal = prevRef.current;
    prevRef.current = value;
    if (
      startVal === value ||
      typeof window === 'undefined' ||
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ||
      typeof window.requestAnimationFrame === 'undefined'
    ) {
      setDisplay(value);
      return undefined;
    }

    const startTime = performance.now();
    const duration = 260;
    let rafId = 0;

    const tick = (now: number) => {
      const p = Math.min(1, (now - startTime) / duration);
      const eased = 1 - Math.pow(1 - p, 3);
      setDisplay(startVal + (value - startVal) * eased);
      if (p < 1) {
        rafId = window.requestAnimationFrame(tick);
      }
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [value]);

  const formatted =
    decimals > 0 ? display.toFixed(decimals) : Math.round(display).toLocaleString();

  return (
    <span className="tabular-nums">
      {prefix}
      {formatted}
      {suffix}
    </span>
  );
}
