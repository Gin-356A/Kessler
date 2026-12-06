import { type DashboardTab, useMissionControl } from '@/state/missionControlContext';
import type { KnowledgeStatusResponse } from '@/types/api';

export function Footer({
  version,
  totalTracked,
  dataSourceStatus,
  knowledgeStatus,
}: {
  version?: string;
  totalTracked?: number;
  dataSourceStatus: string;
  knowledgeStatus?: KnowledgeStatusResponse;
}) {
  const { setActiveTab } = useMissionControl();

  const navigate = (tab: DashboardTab) => {
    setActiveTab(tab);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <footer className="no-print relative z-10 border-t border-[#0B1220]/12 bg-[#FFFFFF] text-[#3B4558]">
      <div className="mx-auto max-w-[1680px] px-6 md:px-10 py-6 flex flex-col xl:flex-row items-start xl:items-center justify-between gap-4 text-sm">
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-sm tabular-nums">
            <span className="font-display text-base font-semibold text-[#0B1220]">Kessler v{version ?? '0.1.0'}</span>
            <span>Catalog: {totalTracked ?? '—'} tracked</span>
            <span>Feed: {dataSourceStatus}</span>
            <span>Handbooks: {knowledgeStatus?.eligible_chunks_count ?? '—'} excerpts</span>
          </div>
          <p className="text-sm text-[#3B4558]">
            Propagated from CelesTrak GP/OMM elements using SGP4 and DOP853. Analytical surveillance only; never approved for spacecraft command uplink.
          </p>
        </div>

        <nav aria-label="Footer" className="flex flex-wrap items-center gap-4 text-sm">
          {(
            [
              ['earth-orbit', 'Orbital Picture'],
              ['conjunctions', 'Conjunctions'],
              ['maneuvers', 'Maneuvers'],
              ['flight-director', 'Flight Director'],
              ['reports', 'Reports'],
              ['analytics', 'Analytics'],
            ] as Array<[DashboardTab, string]>
          ).map(([tab, label]) => (
            <button
              key={tab}
              type="button"
              onClick={() => navigate(tab)}
              className="min-h-12 px-2 text-base text-[#3B4558] hover:text-[#0B1220] underline-offset-4 hover:underline cursor-pointer"
            >
              {label}
            </button>
          ))}
          <span className="hidden sm:inline text-[#0B1220]/20">|</span>
          <a
            href="http://127.0.0.1:8000/docs"
            target="_blank"
            rel="noreferrer"
            className="min-h-12 inline-flex items-center px-2 text-base text-[#3B4558] hover:text-[#0B1220] underline-offset-4 hover:underline"
          >
            OpenAPI
          </a>
          <a
            href="https://celestrak.org/"
            target="_blank"
            rel="noreferrer"
            className="min-h-12 inline-flex items-center px-2 text-base text-[#3B4558] hover:text-[#0B1220] underline-offset-4 hover:underline"
          >
            CelesTrak
          </a>
        </nav>
      </div>
    </footer>
  );
}
