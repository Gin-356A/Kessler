import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { SimulationLabView } from '@/components/dashboard/SimulationLabView';
import {
  MAX_REPRESENTATIVE_FRAGMENTS,
  generateRepresentativeFragments,
  summarizeFragmentDispersion,
} from '@/lib/fragmentation';
import {
  computeEncounterRenderingState,
  formatDistanceAuto,
  interpolateTrajectoryAtTime,
} from '@/lib/simulationPlayback';
import { MissionControlProvider } from '@/state/missionControlContext';
import * as endpoints from '@/api/endpoints';
import type {
  SimulationAvoidanceResponse,
  SimulationCapabilitiesResponse,
  SimulationScenarioMetadata,
  SimulationTrajectoryResponse,
} from '@/types/api';

const MOCK_CAPS: SimulationCapabilitiesResponse = {
  max_half_window_seconds: 600,
  min_step_seconds: 0.25,
  max_step_seconds: 60,
  default_window_before_seconds: 120,
  default_window_after_seconds: 120,
  default_step_seconds: 1,
  max_samples_per_scenario: 2500,
  max_scenarios: 32,
  scenario_ttl_seconds: 1800,
  archived_demo_available: true,
  archived_demo_label: 'Archived prediction — December 2026 orbital snapshot',
  supported_modes: ['predicted_close_approach', 'hypothetical_collision'],
  supported_frames: ['gcrs', 'encounter_local', 'itrf'],
};

function makeScenario(mode: 'predicted_close_approach' | 'hypothetical_collision'): SimulationScenarioMetadata {
  return {
    scenario_id: `sim_test_${mode}`,
    mode,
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
      velocity_note: 'Inertial GCRS relative velocity magnitude.',
    },
    hypothetical_assumption:
      mode === 'hypothetical_collision'
        ? {
            modified_object_role: 'secondary',
            modified_norad_cat_id: 48454,
            applied_displacement_km: [0.3, 0.3, 0],
            applied_displacement_magnitude_km: 0.424616,
            taper_function: 'raised_cosine_c1_window',
            original_miss_distance_km: 0.424616,
            hypothetical_miss_distance_km: 0,
            hypothetical_impact_time_utc: '2026-12-09T03:32:12.712230Z',
            limitations: ['Counterfactual kinematic displacement only; not a physical prediction.'],
          }
        : null,
    physical_vs_display: {
      physical_radii_km: { primary: 0.006, secondary: 0.006 },
      display_scale_note: 'Symbolic display scale.',
      symbolic_model_ids: { primary: 'starlink', secondary: 'starlink' },
      orientation_convention: 'Illustrative velocity-aligned triad.',
    },
    step8_playback: {
      tca_utc: '2026-12-09T03:32:12.712230Z',
      window_start_utc: '2026-12-09T03:30:12.712230Z',
      window_end_utc: '2026-12-09T03:34:12.712230Z',
      recommended_step_seconds: 1,
      tca_offset_seconds: 0,
    },
    step9_impact: {
      impact_time_utc: mode === 'hypothetical_collision' ? '2026-12-09T03:32:12.712230Z' : null,
      impact_location_gcrs_km: mode === 'hypothetical_collision' ? [6800, 0, 0] : null,
      pre_impact_primary_velocity_gcrs_km_s: null,
      pre_impact_secondary_velocity_gcrs_km_s: null,
      illustrative_mass_kg: { primary: 260, secondary: 260 },
      deterministic_seed: 12345,
      fragmentation_model_id: 'nasa_standard_breakup_illustrative_v1',
    },
    step10_avoidance: {
      maneuverable_roles: ['primary', 'secondary'],
      recommended_maneuver_role: 'primary',
      avoidance_trajectory_slot_available: true,
    },
    warnings: [],
    scientific_disclaimer: 'Mode A genuine; Mode B counterfactual.',
  };
}

function makeTrajectory(mode: 'predicted_close_approach' | 'hypothetical_collision'): SimulationTrajectoryResponse {
  return {
    scenario_id: `sim_test_${mode}`,
    mode,
    frame: 'encounter_local',
    window_start_utc: '2026-12-09T03:30:12.712230Z',
    window_end_utc: '2026-12-09T03:34:12.712230Z',
    tca_utc: '2026-12-09T03:32:12.712230Z',
    step_seconds: 1,
    sample_count: 3,
    valid_sample_count: 3,
    invalid_sample_count: 0,
    minimum_sampled_separation_km: mode === 'hypothetical_collision' ? 0 : 0.424616,
    minimum_sampled_separation_t_rel_s: 0,
    samples: [
      {
        t_utc: '2026-12-09T03:30:12.712230Z',
        t_rel_tca_seconds: -120,
        is_tca: false,
        primary_gcrs_km: [6800, -10, 0],
        primary_vel_gcrs_km_s: [0, 7.6, 0],
        secondary_gcrs_km: [6800.4, -10, 0],
        secondary_vel_gcrs_km_s: [0, -7.6, 0],
        primary_local_km: [-5, 0, 0],
        secondary_local_km: [-5, 2, 0],
        primary_itrf_km: [6800, -10, 0],
        secondary_itrf_km: [6800.4, -10, 0],
        separation_km: 2,
        relative_speed_gcrs_km_s: 11.6,
        primary_orientation_quat: [0, 0, 0, 1],
        secondary_orientation_quat: [0, 0, 0, 1],
        valid: true,
        invalid_reason: null,
      },
      {
        t_utc: '2026-12-09T03:32:12.712230Z',
        t_rel_tca_seconds: 0,
        is_tca: true,
        primary_gcrs_km: [6800, 0, 0],
        primary_vel_gcrs_km_s: [0, 7.6, 0],
        secondary_gcrs_km: [6800, 0, 0],
        secondary_vel_gcrs_km_s: [0, -7.6, 0],
        primary_local_km: [0, 0, 0],
        secondary_local_km: [0, mode === 'hypothetical_collision' ? 0 : 0.424616, 0],
        primary_itrf_km: [6800, 0, 0],
        secondary_itrf_km: [6800, 0, 0],
        separation_km: mode === 'hypothetical_collision' ? 0 : 0.424616,
        relative_speed_gcrs_km_s: 11.608258,
        primary_orientation_quat: [0, 0, 0, 1],
        secondary_orientation_quat: [0, 0, 0, 1],
        valid: true,
        invalid_reason: null,
      },
      {
        t_utc: '2026-12-09T03:34:12.712230Z',
        t_rel_tca_seconds: 120,
        is_tca: false,
        primary_gcrs_km: [6800, 10, 0],
        primary_vel_gcrs_km_s: [0, 7.6, 0],
        secondary_gcrs_km: [6800.4, 10, 0],
        secondary_vel_gcrs_km_s: [0, -7.6, 0],
        primary_local_km: [5, 0, 0],
        secondary_local_km: [5, -2, 0],
        primary_itrf_km: [6800, 10, 0],
        secondary_itrf_km: [6800.4, 10, 0],
        separation_km: 2,
        relative_speed_gcrs_km_s: 11.6,
        primary_orientation_quat: [0, 0, 0, 1],
        secondary_orientation_quat: [0, 0, 0, 1],
        valid: true,
        invalid_reason: null,
      },
    ],
    warnings: [],
  };
}

const MOCK_AVOIDANCE: SimulationAvoidanceResponse = {
  scenario_id: 'sim_test_predicted_close_approach',
  target_role: 'primary',
  target_norad_cat_id: 47385,
  target_object_name: 'STARLINK-2105',
  maneuver_burn_utc: '2026-12-09T03:02:12.712230Z',
  maneuver_burn_t_rel_s: -1800,
  delta_v_rtn_m_s: [0, 1, 0],
  delta_v_gcrs_m_s: [0, 1, 0],
  delta_v_magnitude_m_s: 1.0,
  dynamics_model: 'central_plus_j2',
  original_miss_distance_km: 0.424616,
  adjusted_miss_distance_km: 2.85,
  miss_distance_change_km: 2.425384,
  original_tca_utc: '2026-12-09T03:32:12.712230Z',
  adjusted_tca_utc: '2026-12-09T03:32:15.000000Z',
  adjusted_tca_t_rel_s: 2.28777,
  adjusted_minimum_at_window_boundary: false,
  secondary_screening_status: 'not_performed',
  secondary_screening_note: 'Secondary full-catalog screening was not performed.',
  maneuver_authority_note: 'Fuel reserves and command authority are unverified.',
  limitations: ['DOP853 + J2 differential maneuver.'],
  samples: [
    {
      t_utc: '2026-12-09T03:32:12.712230Z',
      t_rel_tca_seconds: 0,
      adjusted_gcrs_km: [6802.85, 0, 0],
      adjusted_local_km: [2.85, 0, 0],
      adjusted_itrf_km: [6802.85, 0, 0],
      adjusted_separation_km: 2.85,
      original_separation_km: 0.424616,
      post_burn: true,
    },
  ],
};

describe('SimulationLabView & Step 8–10 deterministic helpers', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(endpoints, 'fetchSimulationCapabilities').mockResolvedValue(MOCK_CAPS);
  });

  it('interpolates trajectories deterministically, handles invalid samples, and formats distances', () => {
    const traj = makeTrajectory('predicted_close_approach');
    const exactTca = interpolateTrajectoryAtTime(traj.samples, 0, traj.tca_utc);
    expect(exactTca.isExactSample).toBe(true);
    expect(exactTca.isInterpolated).toBe(false);
    expect(exactTca.separationKm).toBeCloseTo(0.424616, 4);

    const mid = interpolateTrajectoryAtTime(traj.samples, -60, traj.tca_utc);
    expect(mid.isExactSample).toBe(false);
    expect(mid.isInterpolated).toBe(true);
    expect(mid.valid).toBe(true);

    const invalidTraj = makeTrajectory('predicted_close_approach');
    invalidTraj.samples[1]!.valid = false;
    invalidTraj.samples[1]!.invalid_reason = 'SGP4 error';
    const invalidMid = interpolateTrajectoryAtTime(invalidTraj.samples, -30, invalidTraj.tca_utc);
    expect(invalidMid.valid).toBe(false);

    expect(formatDistanceAuto(0.4246)).toBe('424.6 m');
    expect(formatDistanceAuto(2.85)).toBe('2.850 km');
  });

  it('computes deterministic rendering state across pre-impact, impact, post-impact, and backward seek', () => {
    const pre = computeEncounterRenderingState({
      mode: 'hypothetical_collision',
      tRelSeconds: -10,
      showFragments: true,
      hasAvoidance: false,
      cameraMode: 'follow_center',
    });
    expect(pre.phase).toBe('hypothetical_pre_impact');
    expect(pre.intactSpacecraftVisible).toBe(true);
    expect(pre.debrisCloudVisible).toBe(false);
    expect(pre.impactFlashVisible).toBe(false);

    const impact = computeEncounterRenderingState({
      mode: 'hypothetical_collision',
      tRelSeconds: 0,
      showFragments: true,
      hasAvoidance: false,
      cameraMode: 'follow_center',
    });
    expect(impact.phase).toBe('hypothetical_impact_transition');
    expect(impact.intactSpacecraftVisible).toBe(false);
    expect(impact.impactFlashVisible).toBe(true);
    expect(impact.debrisCloudVisible).toBe(true);
    expect(impact.cameraTargetKind).toBe('debris_centroid');

    const post = computeEncounterRenderingState({
      mode: 'hypothetical_collision',
      tRelSeconds: 30,
      showFragments: true,
      hasAvoidance: false,
      cameraMode: 'follow_center',
    });
    expect(post.phase).toBe('hypothetical_post_impact');
    expect(post.intactSpacecraftVisible).toBe(false);
    expect(post.impactFlashVisible).toBe(false);
    expect(post.debrisCloudVisible).toBe(true);

    const backPre = computeEncounterRenderingState({
      mode: 'hypothetical_collision',
      tRelSeconds: -10,
      showFragments: true,
      hasAvoidance: false,
      cameraMode: 'follow_center',
    });
    expect(backPre.intactSpacecraftVisible).toBe(true);
    expect(backPre.debrisCloudVisible).toBe(false);
  });

  it('generates deterministic bounded fragments (Step 9)', () => {
    const a = generateRepresentativeFragments(42, 64, 11.6);
    const b = generateRepresentativeFragments(42, 64, 11.6);
    expect(a).toEqual(b);
    expect(a).toHaveLength(64);

    const capped = generateRepresentativeFragments(42, 9999, 11.6);
    expect(capped).toHaveLength(MAX_REPRESENTATIVE_FRAGMENTS);

    const summary = summarizeFragmentDispersion(a, 10);
    expect(summary.maxDispersionRadiusKm).toBeGreaterThan(0);
    expect(Number.isFinite(summary.meanDispersionSpeedKmS)).toBe(true);
  });

  it('supports Mode A playback, Jump to TCA, Step 10 avoidance, and Mode B dispersion in UI', async () => {
    vi.spyOn(endpoints, 'createArchivedDemoSimulation').mockImplementation(async (req) =>
      makeScenario(req.mode),
    );
    vi.spyOn(endpoints, 'fetchSimulationTrajectory').mockImplementation(async (scenarioId) =>
      makeTrajectory(
        scenarioId.includes('hypothetical_collision')
          ? 'hypothetical_collision'
          : 'predicted_close_approach',
      ),
    );
    vi.spyOn(endpoints, 'computeSimulationAvoidance').mockResolvedValue(MOCK_AVOIDANCE);
    vi.spyOn(endpoints, 'clearSimulationAvoidance').mockResolvedValue({
      scenario_id: 'sim_test_predicted_close_approach',
      deleted: true,
    });

    render(
      <MissionControlProvider>
        <SimulationLabView />
      </MissionControlProvider>,
    );

    // Load Mode A archived demo
    fireEvent.click(screen.getByRole('button', { name: /Load Archived Demo/i }));
    await waitFor(() => {
      expect(screen.getByText(/Mode A: Predicted Close Approach \(Genuine\)/i)).toBeInTheDocument();
    });
    expect(screen.queryByText(/No conjunction selected/i)).not.toBeInTheDocument();
    expect(screen.getByText(/STARLINK-2105 vs STARLINK-2654/i)).toBeInTheDocument();
    expect(screen.getByText(/Confidence: MEDIUM/i)).toBeInTheDocument();

    // Jump to TCA
    fireEvent.click(screen.getByRole('button', { name: /Jump to TCA/i }));
    await waitFor(() => {
      expect(screen.getAllByText(/424\.6 m/i).length).toBeGreaterThan(0);
    });

    // Close Approach camera preset
    fireEvent.click(screen.getByRole('button', { name: /^Close Approach$/i }));
    expect((screen.getByLabelText(/Playback speed/i) as HTMLSelectElement).value).toBe('0.25');

    // Compute Step 10 Avoidance
    fireEvent.click(screen.getByRole('button', { name: /Simulate Avoidance/i }));
    await waitFor(() => {
      expect(screen.getByText(/Before-and-After Avoidance Comparison/i)).toBeInTheDocument();
    });
    expect(screen.getAllByText(/2\.850 km/i).length).toBeGreaterThan(0);
    expect(screen.getByText(/Secondary: not_performed/i)).toBeInTheDocument();

    // Changing maneuver inputs marks previous avoidance result as stale
    fireEvent.change(screen.getByLabelText(/Along-track \(m\/s\)/i), { target: { value: '2.0' } });
    await waitFor(() => {
      expect(screen.getByText(/Inputs changed — click Simulate Avoidance/i)).toBeInTheDocument();
    });

    // Clear Avoidance
    fireEvent.click(screen.getByRole('button', { name: /Clear Avoidance/i }));
    await waitFor(() => {
      expect(screen.queryByText(/Before-and-After Avoidance Comparison/i)).not.toBeInTheDocument();
    });

    // Switch to Mode B -> automatically regenerates in Mode B and clears any Mode A state
    fireEvent.click(screen.getByRole('button', { name: /Mode B — Hypothetical Collision/i }));

    await waitFor(() => {
      expect(screen.getByText(/Counterfactual Mode B & Impact Dispersion Metrics/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/0\.000 km/i)).toBeInTheDocument();

    // Jump to TCA -> impact flash & fragments visible, intact spacecraft hidden
    fireEvent.click(screen.getByRole('button', { name: /Jump to TCA/i }));
    await waitFor(() => {
      expect(screen.getByTestId('impact-flash-marker')).toBeInTheDocument();
    });
    expect(screen.queryByTestId('primary-spacecraft-marker')).not.toBeInTheDocument();
    expect(screen.getAllByTestId('fragment-dot').length).toBeGreaterThan(0);

    // Seek backward before impact -> intact spacecraft restored, fragments hidden
    fireEvent.click(screen.getByRole('button', { name: /Restart/i }));
    await waitFor(() => {
      expect(screen.getByTestId('primary-spacecraft-marker')).toBeInTheDocument();
    });
    expect(screen.queryByTestId('fragment-dot')).not.toBeInTheDocument();
  });
});
