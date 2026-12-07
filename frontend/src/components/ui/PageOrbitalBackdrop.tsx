/**
 * Quiet orbital backdrop behind non-globe pages so frosted #F3F5F9 glass surfaces
 * have structured daylight geometry beneath them.
 */
export function PageOrbitalBackdrop({
  variant = 'conjunctions',
}: {
  variant?: 'conjunctions' | 'maneuvers' | 'flight-director' | 'reports' | 'analytics';
}) {
  return (
    <div
      aria-hidden="true"
      className="no-print pointer-events-none fixed inset-0 z-0 overflow-hidden bg-[#FFFFFF]"
    >
      <svg
        viewBox="0 0 1600 900"
        className="h-full w-full"
        preserveAspectRatio="xMidYMid slice"
      >
        <defs>
          <radialGradient id="daylightEarthGlow" cx="76%" cy="58%" r="46%">
            <stop offset="0%" stopColor="rgba(47, 75, 192, 0.08)" />
            <stop offset="65%" stopColor="rgba(220, 230, 242, 0.14)" />
            <stop offset="100%" stopColor="rgba(255, 255, 255, 0)" />
          </radialGradient>
        </defs>

        <circle cx="1220" cy="520" r="390" fill="url(#daylightEarthGlow)" />
        <circle
          cx="1220"
          cy="520"
          r="250"
          fill="none"
          stroke="rgba(11, 18, 32, 0.07)"
          strokeWidth="1.2"
        />

        {variant === 'conjunctions' ? (
          <>
            <ellipse cx="960" cy="460" rx="640" ry="200" transform="rotate(-14 960 460)" fill="none" stroke="rgba(47, 75, 192, 0.12)" strokeWidth="1.4" />
            <ellipse cx="980" cy="460" rx="610" ry="210" transform="rotate(18 980 460)" fill="none" stroke="rgba(200, 30, 75, 0.12)" strokeWidth="1.4" strokeDasharray="5 7" />
          </>
        ) : variant === 'maneuvers' ? (
          <>
            <ellipse cx="920" cy="470" rx="620" ry="215" transform="rotate(-10 920 470)" fill="none" stroke="rgba(11, 18, 32, 0.1)" strokeWidth="1.4" />
            <ellipse cx="950" cy="455" rx="650" ry="225" transform="rotate(-6 950 455)" fill="none" stroke="rgba(11, 122, 92, 0.14)" strokeWidth="1.6" />
          </>
        ) : variant === 'analytics' ? (
          <>
            <circle cx="1220" cy="520" r="310" fill="none" stroke="rgba(148, 98, 0, 0.1)" strokeWidth="1.2" strokeDasharray="3 6" />
            <circle cx="1220" cy="520" r="370" fill="none" stroke="rgba(47, 75, 192, 0.1)" strokeWidth="1.2" />
            <circle cx="1220" cy="520" r="440" fill="none" stroke="rgba(194, 65, 12, 0.09)" strokeWidth="1.2" />
          </>
        ) : (
          <>
            <ellipse cx="1020" cy="490" rx="660" ry="220" transform="rotate(-18 1020 490)" fill="none" stroke="rgba(11, 18, 32, 0.09)" strokeWidth="1.3" />
            <ellipse cx="1020" cy="490" rx="580" ry="180" transform="rotate(11 1020 490)" fill="none" stroke="rgba(148, 98, 0, 0.1)" strokeWidth="1.2" strokeDasharray="4 8" />
          </>
        )}
      </svg>
    </div>
  );
}
