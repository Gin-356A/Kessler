import { Construction } from 'lucide-react';
import { Badge, Button } from '@/components/ui/primitives';
import { type DashboardTab, useMissionControl } from '@/state/missionControlContext';

const TAB_DESCRIPTIONS: Record<Exclude<DashboardTab, 'overview'>, { title: string; summary: string; endpoints: string }> = {
  conjunctions: {
    title: 'Collision Screening & Conjunctions',
    summary:
      'Upcoming in Step 7B. Will integrate conjunction pair selection, TCA countdowns, miss-distance filtering, and deterministic risk classification.',
    endpoints: 'GET /api/collisions/screen · POST /api/risk/assess',
  },
  maneuvers: {
    title: 'Hypothetical Maneuver & Secondary Screening',
    summary:
      'Upcoming in Step 7B. Will connect candidate optimization, nominal vs. maneuvered trajectories, and secondary-screening completeness.',
    endpoints: 'POST /api/maneuvers/optimize · POST /api/maneuvers/assess',
  },
  'flight-director': {
    title: 'AI Flight Director',
    summary:
      'Upcoming in Step 7B. Will surface server-authoritative scientific facts separately from optional grounded explanations and session context.',
    endpoints: 'POST /api/ai/chat · GET /api/ai/sessions/{session_id}',
  },
  reports: {
    title: 'Decision-Support Reports',
    summary:
      'Upcoming in Step 7B. Will generate structured inspection reports directly from verified backend conjunction and maneuver results.',
    endpoints: 'GET /api/maneuvers/results/{result_id}',
  },
};

export function Step7BPlaceholderView({ tab }: { tab: Exclude<DashboardTab, 'overview'> }) {
  const { setActiveTab, selectedNoradId, datasetIdentity } = useMissionControl();
  const info = TAB_DESCRIPTIONS[tab];

  return (
    <div className="flex flex-1 items-center justify-center bg-[#050914] p-6">
      <div className="max-w-lg rounded-md border border-slate-800 bg-[#070d1d] p-5 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-slate-100">
            <Construction className="h-4 w-4 text-amber-400" aria-hidden="true" />
            <h1 className="text-sm font-semibold">{info.title}</h1>
          </div>
          <Badge tone="amber">Unavailable — Step 7B</Badge>
        </div>
        <p className="text-xs leading-relaxed text-slate-300">{info.summary}</p>
        <div className="rounded border border-slate-800 bg-slate-950/70 p-2.5 text-[11px] font-mono text-slate-400 space-y-1">
          <div>Planned Backend Contracts: {info.endpoints}</div>
          <div>Shared Selected NORAD: {selectedNoradId ?? 'None'}</div>
          <div>Shared Dataset Context: {datasetIdentity ?? 'Pending Step 7B binding'}</div>
        </div>
        <div className="pt-1">
          <Button variant="primary" onClick={() => setActiveTab('overview')}>
            Return to 3D Orbital Picture
          </Button>
        </div>
      </div>
    </div>
  );
}
