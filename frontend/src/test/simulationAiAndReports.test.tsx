import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { FlightDirectorView } from '@/components/dashboard/FlightDirectorView';
import { ReportsView } from '@/components/dashboard/ReportsView';
import { SafeMarkdown } from '@/components/common/SafeMarkdown';
import { MissionControlProvider, useMissionControl } from '@/state/missionControlContext';
import * as endpoints from '@/api/endpoints';
import type { DecisionSupportResponse, SimulationScenarioMetadata } from '@/types/api';
import { useEffect } from 'react';

const MOCK_SCENARIO: SimulationScenarioMetadata = {
  scenario_id: 'sim_step11_demo',
  mode: 'predicted_close_approach',
  status: 'ready',
  created_at_utc: '2026-12-09T00:00:00Z',
  expires_at_utc: '2026-12-09T00:30:00Z',
  window_before_seconds: 120,
  window_after_seconds: 120,
  step_seconds: 1,
  sample_count: 3,
  primary_object: {
    norad_cat_id: 47385,
    object_name: 'STARLINK-2105',
    category: 'starlink',
    role: 'primary',
    epoch: '2026-12-08T10:00:00Z',
    orbital_element_age_days: 0.7,
    symbolic_model_id: 'starlink',
  },
  secondary_object: {
    norad_cat_id: 48454,
    object_name: 'STARLINK-2654',
    category: 'starlink',
    role: 'secondary',
    epoch: '2026-12-08T10:00:00Z',
    orbital_element_age_days: 0.7,
    symbolic_model_id: 'starlink',
  },
  source: {
    source_type: 'archived_demo',
    source_label: 'Archived prediction — December 2026 orbital snapshot',
    event_id: 'ce751ce2b5ae2a3d',
    dataset_id: 'd5a2416fade8d181',
    job_id: null,
    evaluation_reference_time_utc: '2026-12-08T18:42:59Z',
    screening_completeness: 'complete',
    orbital_element_ages_days: { primary: 0.7, secondary: 0.7 },
    original_tca_utc: '2026-12-09T03:32:12.712230Z',
    original_miss_distance_km: 0.424616,
    original_relative_velocity_km_s: 11.608258,
    original_risk_score: 76.7865,
    original_risk_classification: 'CRITICAL',
    scientific_confidence: 'MEDIUM',
  },
  encounter_local_frame: {
    frame_name: 'ENCOUNTER_LOCAL',
    origin_description: 'Primary object GCRS position at TCA',
    origin_gcrs_km: [6800, 0, 0],
    origin_velocity_gcrs_km_s: [0, 7.6, 0],
    x_axis_gcrs: [1, 0, 0],
    y_axis_gcrs: [0, 1, 0],
    z_axis_gcrs: [0, 0, 1],
    degenerate_fallback_used: false,
    velocity_note: 'Inertial GCRS relative velocity.',
  },
  hypothetical_assumption: null,
  physical_vs_display: {
    physical_radii_km: { primary: 0.006, secondary: 0.006 },
    display_scale_note: 'Symbolic display scale.',
    symbolic_model_ids: { primary: 'starlink', secondary: 'starlink' },
    orientation_convention: 'Illustrative.',
  },
  step8_playback: {
    tca_utc: '2026-12-09T03:32:12.712230Z',
    window_start_utc: '2026-12-09T03:30:12.712230Z',
    window_end_utc: '2026-12-09T03:34:12.712230Z',
    recommended_step_seconds: 1,
    tca_offset_seconds: 0,
  },
  step9_impact: {
    impact_time_utc: null,
    impact_location_gcrs_km: null,
    pre_impact_primary_velocity_gcrs_km_s: null,
    pre_impact_secondary_velocity_gcrs_km_s: null,
    illustrative_mass_kg: { primary: 260, secondary: 260 },
    deterministic_seed: 12345,
    fragmentation_model_id: 'illustrative_v1',
  },
  step10_avoidance: {
    maneuverable_roles: ['primary', 'secondary'],
    recommended_maneuver_role: 'primary',
    avoidance_trajectory_slot_available: true,
  },
  warnings: [],
  scientific_disclaimer: 'Disclaimer.',
};

function SeedSimulationContext({ children }: { children: React.ReactNode }) {
  const { setLatestSimulationScenario, setSimulationAiContext } = useMissionControl();
  useEffect(() => {
    setLatestSimulationScenario(MOCK_SCENARIO);
    setSimulationAiContext({
      scenarioId: MOCK_SCENARIO.scenario_id,
      scenarioVersion: 'sc_v1',
      avoidanceVersion: 'none',
      avoidanceStale: false,
    });
  }, [setLatestSimulationScenario, setSimulationAiContext]);
  return <>{children}</>;
}

describe('Step 11 FlightDirector & Reports simulation integration', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('displays active simulation context in FlightDirectorView and sends scenario_id on chat', async () => {
    vi.spyOn(endpoints, 'createAiSession').mockResolvedValue({
      session_id: 'ai_sess_1234567890abcdef',
      context_version: 1,
      created_at_utc: '2026-12-09T00:00:00Z',
      expires_at_utc: '2026-12-09T01:00:00Z',
      security_note: 'Mock session.',
    });
    const chatSpy = vi.spyOn(endpoints, 'sendAiChat').mockResolvedValue({
      schema_version: '1.0.0',
      request_id: 'req_1',
      session_id: 'ai_sess_1234567890abcdef',
      context_version: 2,
      generated_at_utc: '2026-12-09T00:00:01Z',
      resolved_intent: 'conjunction_analysis',
      outcome_status: 'succeeded_deterministic',
      direct_answer: 'Deterministic Simulation Assessment: 424.6 m separation, CRITICAL risk.',
      authoritative_facts: [],
      ai_interpretation: null,
      risk_summary: null,
      modeled_constraint_outcome: null,
      resolved_citations: [],
      suggested_next_steps: [],
      missing_information: [],
      uncertainty_and_limitations: [],
      provenance: {
        dataset_id: 'd5a2416fade8d181',
        dataset_metadata_digest: null,
        data_origin: 'fixed_demonstration',
        evaluation_reference_time_utc: '2026-12-08T18:42:59Z',
        screening_completeness: 'complete',
        maneuver_dynamics_model: null,
        evidence_lease_released: true,
      },
      physics_completeness: 'complete',
      evidence_sufficiency: 'sufficient',
      validation_status: 'deterministically_verified',
      is_abstention: false,
      server_claim_basis: 'trusted_physics',
      timings: { total_ms: 5 },
      warnings: [],
      error: null,
    } as DecisionSupportResponse);

    render(
      <MissionControlProvider>
        <SeedSimulationContext>
          <FlightDirectorView />
        </SeedSimulationContext>
      </MissionControlProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText(/STARLINK-2105 vs STARLINK-2654/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: /Explain encounter/i }));
    await waitFor(() => {
      expect(chatSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          simulation_scenario_id: 'sim_step11_demo',
          expected_simulation_version: 'sc_v1',
        }),
      );
    });
  });

  it('renders simulation dossier in ReportsView and triggers PDF export', async () => {
    const pdfSpy = vi.spyOn(endpoints, 'downloadSimulationReportPdf').mockResolvedValue({
      blob: new Blob(['%PDF-1.4'], { type: 'application/pdf' }),
      filename: 'kessler-simulation-sim_step11_demo.pdf',
    });
    vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:mock');
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});

    render(
      <MissionControlProvider>
        <SeedSimulationContext>
          <ReportsView />
        </SeedSimulationContext>
      </MissionControlProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText(/Simulation Laboratory Dossier \(sim_step11_demo\)/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: /Download Simulation PDF/i }));
    await waitFor(() => {
      expect(pdfSpy).toHaveBeenCalledWith('sim_step11_demo', null, null);
    });
  });

  it('renders SafeMarkdown without raw syntax or unsafe javascript links', () => {
    render(
      <SafeMarkdown
        content={
          '**Mode A**: *CRITICAL* Miss `0.424616 km`.\n\n> Authoritative note\n\n| Metric | Value |\n|---|---|\n| Miss | 0.424616 km |\n\n- [Safe Link](https://nasa.gov)\n- [Bad Link](javascript:alert(1))'
        }
      />,
    );
    expect(screen.getAllByText('Mode A').length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('CRITICAL').tagName).toBe('EM');
    expect(screen.getAllByText('0.424616 km').length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('Authoritative note')).toBeInTheDocument();
    expect(screen.getByRole('table')).toBeInTheDocument();
    expect(screen.queryByText(/\*\*Mode A\*\*/)).not.toBeInTheDocument();
    const safeLink = screen.getByRole('link', { name: 'Safe Link' });
    expect(safeLink).toHaveAttribute('href', 'https://nasa.gov');
    expect(screen.queryByRole('link', { name: /Bad Link/ })).not.toBeInTheDocument();
    expect(screen.getByText(/Bad Link/)).toBeInTheDocument();
  });
});
