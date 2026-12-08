export function Footer({ version }: { version?: string }) {
  const pkgVersion = typeof __APP_VERSION__ === 'string' && __APP_VERSION__.trim() ? __APP_VERSION__ : undefined;
  const resolvedVersion = version?.trim() || pkgVersion;

  return (
    <footer className="no-print relative z-10 border-t border-[#0B1220]/12 bg-[#FFFFFF] text-[#3B4558] text-sm">
      <div className="mx-auto max-w-[1680px] px-6 md:px-10 py-4 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2 text-sm text-[#3B4558]">
        <span>{resolvedVersion ? `Kessler ${resolvedVersion}` : 'Kessler'}</span>
        <div className="flex flex-col sm:flex-row sm:items-center gap-1 sm:gap-4">
          <span>
            Data: CelesTrak. Orbits: SGP4. For analysis only, not approved for spacecraft commands.
          </span>
          <span>Intro video: NASA&apos;s Scientific Visualization Studio.</span>
        </div>
      </div>
    </footer>
  );
}
