import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Cartesian2,
  Cartesian3,
  Color,
  EllipsoidTerrainProvider,
  GridImageryProvider,
  HeadingPitchRange,
  ImageryLayer,
  LabelCollection,
  LabelStyle,
  Material,
  Matrix4,
  Model,
  PointPrimitiveCollection,
  PolylineCollection,
  Transforms,
  Viewer,
} from 'cesium';
import type {
  SimulationScenarioMetadata,
  SimulationTrajectoryResponse,
} from '@/types/api';
import {
  type EncounterCameraMode,
  type InterpolatedEncounterState,
  computeEncounterRenderingState,
  formatDistanceAuto,
  interpolateTrajectoryAtTime,
} from '@/lib/simulationPlayback';
import { summarizeFragmentDispersion, type FragmentPointSample } from '@/lib/fragmentation';

export interface AvoidanceOverlayTrajectory {
  label: string;
  targetRole: 'primary' | 'secondary';
  samples: Array<{
    t_rel_tca_seconds: number;
    itrf_km: [number, number, number];
    local_km: [number, number, number];
    adjusted_separation_km: number;
  }>;
  maneuverBurnTRelS: number | null;
  adjustedTcaLocalKm: [number, number, number] | null;
}

interface Encounter3DViewportProps {
  scenario: SimulationScenarioMetadata;
  trajectory: SimulationTrajectoryResponse;
  tRelRef: React.MutableRefObject<number>;
  cameraMode: EncounterCameraMode;
  cameraResetTrigger: number;
  visualScaleMultiplier: number;
  showOriginalTrajectories: boolean;
  showAdjustedTrajectory: boolean;
  showFragments: boolean;
  fragments: readonly FragmentPointSample[];
  avoidanceOverlay: AvoidanceOverlayTrajectory | null;
  onLiveStateSample?: (state: InterpolatedEncounterState, adjustedSepKm: number | null) => void;
}

function modelUrlForSymbolicId(symbolicId: string): string | null {
  if (symbolicId === 'iss') return '/models/iss.glb';
  if (symbolicId === 'starlink') return '/models/starlink.glb';
  return null;
}

function itrfKmToCartesian3(km: [number, number, number]): Cartesian3 {
  return new Cartesian3(km[0] * 1000, km[1] * 1000, km[2] * 1000);
}

function interpolateAvoidanceAtTime(
  overlay: AvoidanceOverlayTrajectory | null,
  tRel: number,
): { itrfKm: [number, number, number]; localKm: [number, number, number]; sepKm: number } | null {
  if (!overlay || overlay.samples.length === 0) return null;
  const arr = overlay.samples;
  if (tRel <= arr[0]!.t_rel_tca_seconds) {
    const s = arr[0]!;
    return { itrfKm: s.itrf_km, localKm: s.local_km, sepKm: s.adjusted_separation_km };
  }
  if (tRel >= arr[arr.length - 1]!.t_rel_tca_seconds) {
    const s = arr[arr.length - 1]!;
    return { itrfKm: s.itrf_km, localKm: s.local_km, sepKm: s.adjusted_separation_km };
  }
  let lo = 0;
  let hi = arr.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid]!.t_rel_tca_seconds <= tRel) lo = mid;
    else hi = mid;
  }
  const s0 = arr[lo]!;
  const s1 = arr[hi]!;
  const dt = s1.t_rel_tca_seconds - s0.t_rel_tca_seconds;
  const alpha = dt > 1e-6 ? (tRel - s0.t_rel_tca_seconds) / dt : 0;
  return {
    itrfKm: [
      s0.itrf_km[0] + (s1.itrf_km[0] - s0.itrf_km[0]) * alpha,
      s0.itrf_km[1] + (s1.itrf_km[1] - s0.itrf_km[1]) * alpha,
      s0.itrf_km[2] + (s1.itrf_km[2] - s0.itrf_km[2]) * alpha,
    ],
    localKm: [
      s0.local_km[0] + (s1.local_km[0] - s0.local_km[0]) * alpha,
      s0.local_km[1] + (s1.local_km[1] - s0.local_km[1]) * alpha,
      s0.local_km[2] + (s1.local_km[2] - s0.local_km[2]) * alpha,
    ],
    sepKm:
      s0.adjusted_separation_km +
      (s1.adjusted_separation_km - s0.adjusted_separation_km) * alpha,
  };
}

export function Encounter3DViewport({
  scenario,
  trajectory,
  tRelRef,
  cameraMode,
  cameraResetTrigger,
  visualScaleMultiplier,
  showOriginalTrajectories,
  showAdjustedTrajectory,
  showFragments,
  fragments,
  avoidanceOverlay,
  onLiveStateSample,
}: Encounter3DViewportProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<Viewer | null>(null);
  const modelsRef = useRef<{ primary: Model | null; secondary: Model | null }>({
    primary: null,
    secondary: null,
  });
  const markersRef = useRef<PointPrimitiveCollection | null>(null);
  const fragmentPointsRef = useRef<PointPrimitiveCollection | null>(null);
  const polylinesRef = useRef<PolylineCollection | null>(null);
  const chordPolylinesRef = useRef<PolylineCollection | null>(null);
  const labelsRef = useRef<LabelCollection | null>(null);

  const [webglUnavailable, setWebglUnavailable] = useState(false);
  const [fallbackTick, setFallbackTick] = useState(0);

  const latestPropsRef = useRef({
    scenario,
    trajectory,
    cameraMode,
    visualScaleMultiplier,
    showOriginalTrajectories,
    showAdjustedTrajectory,
    showFragments,
    fragments,
    avoidanceOverlay,
    onLiveStateSample,
  });
  latestPropsRef.current = {
    scenario,
    trajectory,
    cameraMode,
    visualScaleMultiplier,
    showOriginalTrajectories,
    showAdjustedTrajectory,
    showFragments,
    fragments,
    avoidanceOverlay,
    onLiveStateSample,
  };

  // Initialize Cesium Viewer once per mount (with clean WebGL fallback)
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    let viewer: Viewer | null = null;
    try {
      viewer = new Viewer(el, {
        animation: false,
        baseLayerPicker: false,
        fullscreenButton: false,
        geocoder: false,
        homeButton: false,
        infoBox: false,
        navigationHelpButton: false,
        sceneModePicker: false,
        selectionIndicator: false,
        timeline: false,
        creditContainer: document.createElement('div'),
        terrainProvider: new EllipsoidTerrainProvider(),
        baseLayer: ImageryLayer.fromProviderAsync(
          Promise.resolve(
            new GridImageryProvider({
              cells: 8,
              color: Color.fromCssColorString('#1E293B'),
              glowColor: Color.fromCssColorString('#334155'),
              backgroundColor: Color.fromCssColorString('#060B16'),
            }),
          ),
        ),
        useDefaultRenderLoop: true,
        requestRenderMode: false,
      });
    } catch {
      setWebglUnavailable(true);
      return;
    }

    viewerRef.current = viewer;
    viewer.scene.globe.enableLighting = false;
    viewer.scene.backgroundColor = Color.fromCssColorString('#040812');
    viewer.scene.screenSpaceCameraController.minimumZoomDistance = 150;
    viewer.scene.screenSpaceCameraController.maximumZoomDistance = 30_000_000;

    const polylines = new PolylineCollection();
    const chordPolylines = new PolylineCollection();
    const markers = new PointPrimitiveCollection();
    const fragCollection = new PointPrimitiveCollection();
    const labels = new LabelCollection();

    viewer.scene.primitives.add(polylines);
    viewer.scene.primitives.add(chordPolylines);
    viewer.scene.primitives.add(markers);
    viewer.scene.primitives.add(fragCollection);
    viewer.scene.primitives.add(labels);

    polylinesRef.current = polylines;
    chordPolylinesRef.current = chordPolylines;
    markersRef.current = markers;
    fragmentPointsRef.current = fragCollection;
    labelsRef.current = labels;

    let disposed = false;
    const loadModels = async () => {
      const priUrl = modelUrlForSymbolicId(scenario.primary_object.symbolic_model_id);
      const secUrl = modelUrlForSymbolicId(scenario.secondary_object.symbolic_model_id);
      try {
        if (priUrl) {
          const priModel = await Model.fromGltfAsync({
            url: priUrl,
            modelMatrix: Matrix4.IDENTITY,
            scale: 40 * visualScaleMultiplier,
            minimumPixelSize: 28,
            maximumScale: 4000,
          });
          if (!disposed && viewer && !viewer.isDestroyed()) {
            viewer.scene.primitives.add(priModel);
            modelsRef.current.primary = priModel;
          }
        }
        if (secUrl) {
          const secModel = await Model.fromGltfAsync({
            url: secUrl,
            modelMatrix: Matrix4.IDENTITY,
            scale: 40 * visualScaleMultiplier,
            minimumPixelSize: 28,
            maximumScale: 4000,
          });
          if (!disposed && viewer && !viewer.isDestroyed()) {
            viewer.scene.primitives.add(secModel);
            modelsRef.current.secondary = secModel;
          }
        }
      } catch {
        // Fallback point markers still render cleanly
      }
    };
    void loadModels();

    return () => {
      disposed = true;
      modelsRef.current = { primary: null, secondary: null };
      polylinesRef.current = null;
      chordPolylinesRef.current = null;
      markersRef.current = null;
      fragmentPointsRef.current = null;
      labelsRef.current = null;
      if (viewer && !viewer.isDestroyed()) {
        viewer.destroy();
      }
      viewerRef.current = null;
    };
  }, [scenario.primary_object.symbolic_model_id, scenario.secondary_object.symbolic_model_id]);

  // Update trajectory polylines only when trajectory or visibility toggles change
  useEffect(() => {
    const polylines = polylinesRef.current;
    if (!polylines) return;
    polylines.removeAll();

    if (showOriginalTrajectories) {
      const priPts: Cartesian3[] = [];
      const secPts: Cartesian3[] = [];
      for (const s of trajectory.samples) {
        if (s.valid && s.primary_itrf_km && s.secondary_itrf_km) {
          priPts.push(itrfKmToCartesian3(s.primary_itrf_km));
          secPts.push(itrfKmToCartesian3(s.secondary_itrf_km));
        }
      }
      if (priPts.length >= 2) {
        polylines.add({
          positions: priPts,
          width: 2.0,
          material: Material.fromType('Color', { color: Color.fromCssColorString('#38BDF8') }),
        });
      }
      if (secPts.length >= 2) {
        polylines.add({
          positions: secPts,
          width: 2.0,
          material: Material.fromType('Color', {
            color: Color.fromCssColorString(
              scenario.mode === 'hypothetical_collision' ? '#F87171' : '#FBBF24',
            ),
          }),
        });
      }
    }

    if (showAdjustedTrajectory && avoidanceOverlay && avoidanceOverlay.samples.length >= 2) {
      const adjPts = avoidanceOverlay.samples.map((s) => itrfKmToCartesian3(s.itrf_km));
      polylines.add({
        positions: adjPts,
        width: 2.5,
        material: Material.fromType('Color', { color: Color.fromCssColorString('#10B981') }),
      });
    }
  }, [
    avoidanceOverlay,
    scenario.mode,
    showAdjustedTrajectory,
    showOriginalTrajectories,
    trajectory,
  ]);

  // Handle Free Orbit unlock & explicit camera mode transitions / resets
  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || viewer.isDestroyed()) return;
    if (cameraMode === 'free_orbit') {
      viewer.camera.lookAtTransform(Matrix4.IDENTITY);
      return;
    }

    const tRel = tRelRef.current;
    const state = interpolateTrajectoryAtTime(trajectory.samples, tRel, trajectory.tca_utc);
    if (!state.valid || !state.primaryItrfKm || !state.secondaryItrfKm) return;

    const pri = itrfKmToCartesian3(state.primaryItrfKm);
    const sec = itrfKmToCartesian3(state.secondaryItrfKm);
    const mid = Cartesian3.midpoint(pri, sec, new Cartesian3());
    const sepMeters = Cartesian3.distance(pri, sec);

    const target =
      cameraMode === 'track_primary'
        ? pri
        : cameraMode === 'track_secondary'
          ? sec
          : mid;

    const range =
      cameraMode === 'close_approach'
        ? Math.max(2500, Math.min(2_500_000, sepMeters * 3.0))
        : cameraMode === 'overview'
          ? Math.max(3000, Math.min(2_500_000, sepMeters * 2.4))
          : cameraMode === 'follow_center'
            ? Math.max(2500, Math.min(2_500_000, sepMeters * 2.2))
            : 6000;

    viewer.camera.lookAt(target, new HeadingPitchRange(0.4, -0.35, range));
  }, [cameraMode, cameraResetTrigger, trajectory, tRelRef]);

  // Animation / sync loop updating Cesium primitives in-place without React re-renders
  useEffect(() => {
    let rafId = 0;
    let lastFallbackNotify = 0;

    const tick = (nowMs: number) => {
      const {
        scenario: sc,
        trajectory: traj,
        cameraMode: camMode,
        visualScaleMultiplier: scaleMult,
        showAdjustedTrajectory: showAdj,
        showFragments: showFrags,
        fragments: frags,
        avoidanceOverlay: avoidOverlay,
        onLiveStateSample: notify,
      } = latestPropsRef.current;

      const tRel = tRelRef.current;
      const state = interpolateTrajectoryAtTime(traj.samples, tRel, traj.tca_utc);
      const adjState =
        showAdj && avoidOverlay ? interpolateAvoidanceAtTime(avoidOverlay, tRel) : null;

      const renderState = computeEncounterRenderingState({
        mode: sc.mode,
        tRelSeconds: tRel,
        showFragments: showFrags,
        hasAvoidance: Boolean(avoidOverlay),
        cameraMode: camMode,
      });

      const viewer = viewerRef.current;
      if (viewer && !viewer.isDestroyed() && state.valid && state.primaryItrfKm && state.secondaryItrfKm) {
        const priPos = itrfKmToCartesian3(state.primaryItrfKm);
        const secPos = itrfKmToCartesian3(state.secondaryItrfKm);

        if (modelsRef.current.primary) {
          modelsRef.current.primary.show = renderState.intactSpacecraftVisible;
          modelsRef.current.primary.modelMatrix = Transforms.eastNorthUpToFixedFrame(priPos);
          modelsRef.current.primary.scale = 40 * scaleMult;
        }
        if (modelsRef.current.secondary) {
          modelsRef.current.secondary.show = renderState.intactSpacecraftVisible;
          modelsRef.current.secondary.modelMatrix = Transforms.eastNorthUpToFixedFrame(secPos);
          modelsRef.current.secondary.scale = 40 * scaleMult;
        }

        const markers = markersRef.current;
        if (markers) {
          markers.removeAll();
          if (renderState.intactSpacecraftVisible) {
            markers.add({
              position: priPos,
              pixelSize: 7,
              color: Color.fromCssColorString('#38BDF8'),
            });
            markers.add({
              position: secPos,
              pixelSize: 7,
              color: Color.fromCssColorString(
                sc.mode === 'hypothetical_collision' ? '#EF4444' : '#FBBF24',
              ),
            });
          }
          if (adjState) {
            markers.add({
              position: itrfKmToCartesian3(adjState.itrfKm),
              pixelSize: 8,
              color: Color.fromCssColorString('#10B981'),
            });
          }
          if (renderState.impactFlashVisible) {
            markers.add({
              position: priPos,
              pixelSize: 28,
              color: Color.fromCssColorString('#F97316'),
            });
          }
        }

        const chordPolylines = chordPolylinesRef.current;
        if (chordPolylines) {
          chordPolylines.removeAll();
          if (renderState.intactSpacecraftVisible) {
            chordPolylines.add({
              positions: [priPos, secPos],
              width: 1.5,
              material: Material.fromType('Color', {
                color: Color.fromCssColorString('#E2E8F0').withAlpha(0.75),
              }),
            });
          }
        }

        const labels = labelsRef.current;
        if (labels) {
          labels.removeAll();
          if (renderState.intactSpacecraftVisible) {
            labels.add({
              position: priPos,
              text: sc.primary_object.object_name,
              font: '11px "Instrument Sans", sans-serif',
              style: LabelStyle.FILL_AND_OUTLINE,
              fillColor: Color.fromCssColorString('#38BDF8'),
              outlineColor: Color.BLACK,
              outlineWidth: 2,
              pixelOffset: new Cartesian2(0, -18),
            });
            labels.add({
              position: secPos,
              text: sc.secondary_object.object_name,
              font: '11px "Instrument Sans", sans-serif',
              style: LabelStyle.FILL_AND_OUTLINE,
              fillColor: Color.fromCssColorString(
                sc.mode === 'hypothetical_collision' ? '#F87171' : '#FBBF24',
              ),
              outlineColor: Color.BLACK,
              outlineWidth: 2,
              pixelOffset: new Cartesian2(0, 18),
            });
            if (state.separationKm !== null) {
              const mid = Cartesian3.midpoint(priPos, secPos, new Cartesian3());
              labels.add({
                position: mid,
                text: formatDistanceAuto(state.separationKm),
                font: '11px "IBM Plex Mono", monospace',
                style: LabelStyle.FILL_AND_OUTLINE,
                fillColor: Color.WHITE,
                outlineColor: Color.BLACK,
                outlineWidth: 2,
                pixelOffset: new Cartesian2(8, -8),
              });
            }
          }
          if (adjState) {
            labels.add({
              position: itrfKmToCartesian3(adjState.itrfKm),
              text: `Avoidance (${formatDistanceAuto(adjState.sepKm)})`,
              font: '11px "IBM Plex Mono", monospace',
              style: LabelStyle.FILL_AND_OUTLINE,
              fillColor: Color.fromCssColorString('#10B981'),
              outlineColor: Color.BLACK,
              outlineWidth: 2,
              pixelOffset: new Cartesian2(0, -20),
            });
          }
          if (renderState.impactFlashVisible) {
            labels.add({
              position: priPos,
              text: 'HYPOTHETICAL IMPACT (COUNTERFACTUAL)',
              font: '11px "IBM Plex Mono", monospace',
              style: LabelStyle.FILL_AND_OUTLINE,
              fillColor: Color.fromCssColorString('#FDBA74'),
              outlineColor: Color.BLACK,
              outlineWidth: 2,
              pixelOffset: new Cartesian2(0, -24),
            });
          }
        }

        const fragPoints = fragmentPointsRef.current;
        if (fragPoints) {
          fragPoints.removeAll();
          if (renderState.debrisCloudVisible && frags.length > 0) {
            const dtImpact = renderState.elapsedPostImpactSeconds;
            for (const f of frags) {
              const xKm = state.primaryItrfKm[0] + f.dx_km + f.vx_km_s * dtImpact;
              const yKm = state.primaryItrfKm[1] + f.dy_km + f.vy_km_s * dtImpact;
              const zKm = state.primaryItrfKm[2] + f.dz_km + f.vz_km_s * dtImpact;
              fragPoints.add({
                position: itrfKmToCartesian3([xKm, yKm, zKm]),
                pixelSize: 5,
                color: Color.fromCssColorString('#FB923C'),
              });
            }
          }
        }

        // Dynamic camera framing (skipped in free_orbit so user controls are never overridden)
        if (camMode !== 'free_orbit') {
          const sepMeters = Cartesian3.distance(priPos, secPos);
          if (renderState.cameraTargetKind === 'debris_centroid') {
            const dispSummary = summarizeFragmentDispersion(
              frags,
              renderState.elapsedPostImpactSeconds,
            );
            const cloudRange = Math.max(
              4000,
              Math.min(2_500_000, dispSummary.maxDispersionRadiusKm * 1000 * 3.2),
            );
            viewer.camera.lookAt(priPos, new HeadingPitchRange(0.4, -0.35, cloudRange));
          } else if (camMode === 'follow_center' || camMode === 'close_approach') {
            const mid = Cartesian3.midpoint(priPos, secPos, new Cartesian3());
            const targetRange =
              camMode === 'close_approach'
                ? Math.max(2500, Math.min(2_500_000, sepMeters * 3.0))
                : Math.max(2500, Math.min(2_500_000, sepMeters * 2.2));
            viewer.camera.lookAt(mid, new HeadingPitchRange(0.4, -0.35, targetRange));
          } else if (camMode === 'track_primary') {
            viewer.camera.lookAt(priPos, new HeadingPitchRange(0.4, -0.35, 6000));
          } else if (camMode === 'track_secondary') {
            viewer.camera.lookAt(secPos, new HeadingPitchRange(0.4, -0.35, 6000));
          }
        }
      }

      if (nowMs - lastFallbackNotify > 80) {
        lastFallbackNotify = nowMs;
        if (notify) notify(state, adjState?.sepKm ?? null);
        if (webglUnavailable) setFallbackTick((c) => (c + 1) % 100000);
      }

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [tRelRef, webglUnavailable]);

  // Lightweight 3D-projected SVG fallback when WebGL is unavailable (e.g. JSDOM / headless)
  const fallbackProjection = useMemo(() => {
    void fallbackTick;
    const tRel = tRelRef.current;
    const state = interpolateTrajectoryAtTime(trajectory.samples, tRel, trajectory.tca_utc);
    const adjState =
      showAdjustedTrajectory && avoidanceOverlay
        ? interpolateAvoidanceAtTime(avoidanceOverlay, tRel)
        : null;
    const renderState = computeEncounterRenderingState({
      mode: scenario.mode,
      tRelSeconds: tRel,
      showFragments,
      hasAvoidance: Boolean(avoidanceOverlay),
      cameraMode,
    });

    const valid = trajectory.samples.filter(
      (s) => s.valid && s.primary_local_km !== null && s.secondary_local_km !== null,
    );
    if (valid.length === 0) return null;

    let maxAbs = 1.0;
    for (const s of valid) {
      for (const c of [...s.primary_local_km!, ...s.secondary_local_km!]) {
        maxAbs = Math.max(maxAbs, Math.abs(c));
      }
    }
    const span = maxAbs * 1.25;
    const w = 560;
    const h = 300;
    const project = (pt: [number, number, number]) => {
      const px = (pt[0] - pt[2] * 0.35) / span;
      const py = (pt[1] + pt[2] * 0.25) / span;
      return {
        x: w / 2 + px * (w * 0.4),
        y: h / 2 - py * (h * 0.4),
      };
    };

    const priPath = valid
      .map((s, idx) => {
        const p = project(s.primary_local_km!);
        return `${idx === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`;
      })
      .join(' ');
    const secPath = valid
      .map((s, idx) => {
        const p = project(s.secondary_local_km!);
        return `${idx === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`;
      })
      .join(' ');
    const adjPath =
      showAdjustedTrajectory && avoidanceOverlay && avoidanceOverlay.samples.length >= 2
        ? avoidanceOverlay.samples
            .map((s, idx) => {
              const p = project(s.local_km);
              return `${idx === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`;
            })
            .join(' ')
        : null;

    const priDot = state.primaryLocalKm ? project(state.primaryLocalKm) : null;
    const secDot = state.secondaryLocalKm ? project(state.secondaryLocalKm) : null;
    const adjDot = adjState ? project(adjState.localKm) : null;

    const activeFragments =
      renderState.debrisCloudVisible && state.primaryLocalKm
        ? fragments.map((f) => {
            const dt = renderState.elapsedPostImpactSeconds;
            const fx = state.primaryLocalKm![0] + f.dx_km + f.vx_km_s * dt;
            const fy = state.primaryLocalKm![1] + f.dy_km + f.vy_km_s * dt;
            const fz = state.primaryLocalKm![2] + f.dz_km + f.vz_km_s * dt;
            return { id: f.id, ...project([fx, fy, fz]) };
          })
        : [];

    return {
      w,
      h,
      priPath,
      secPath,
      adjPath,
      priDot,
      secDot,
      adjDot,
      activeFragments,
      renderState,
      separationLabel: formatDistanceAuto(state.separationKm),
    };
  }, [
    avoidanceOverlay,
    cameraMode,
    fallbackTick,
    fragments,
    scenario.mode,
    showAdjustedTrajectory,
    showFragments,
    tRelRef,
    trajectory.samples,
    trajectory.tca_utc,
  ]);

  if (webglUnavailable) {
    return (
      <div
        className="relative overflow-hidden rounded-xl border border-[#0B1220]/15 bg-[#040812]"
        data-testid="encounter-3d-fallback"
      >
        {fallbackProjection ? (
          <svg
            viewBox={`0 0 ${fallbackProjection.w} ${fallbackProjection.h}`}
            className="h-[320px] w-full"
            role="img"
            aria-label="3D encounter isometric projection"
          >
            {showOriginalTrajectories ? (
              <>
                <path d={fallbackProjection.priPath} fill="none" stroke="#38BDF8" strokeWidth={2} />
                <path
                  d={fallbackProjection.secPath}
                  fill="none"
                  stroke={scenario.mode === 'hypothetical_collision' ? '#F87171' : '#FBBF24'}
                  strokeWidth={2}
                  strokeDasharray={scenario.mode === 'hypothetical_collision' ? '6 3' : undefined}
                />
              </>
            ) : null}
            {fallbackProjection.adjPath ? (
              <path
                d={fallbackProjection.adjPath}
                fill="none"
                stroke="#10B981"
                strokeWidth={2.5}
              />
            ) : null}
            {fallbackProjection.renderState.intactSpacecraftVisible &&
            fallbackProjection.priDot &&
            fallbackProjection.secDot ? (
              <line
                x1={fallbackProjection.priDot.x}
                y1={fallbackProjection.priDot.y}
                x2={fallbackProjection.secDot.x}
                y2={fallbackProjection.secDot.y}
                stroke="rgba(226,232,240,0.65)"
                strokeWidth={1.2}
                strokeDasharray="3 3"
              />
            ) : null}
            {fallbackProjection.renderState.impactFlashVisible && fallbackProjection.priDot ? (
              <circle
                cx={fallbackProjection.priDot.x}
                cy={fallbackProjection.priDot.y}
                r={18}
                fill="rgba(251,146,60,0.45)"
                stroke="#F97316"
                strokeWidth={2}
                data-testid="impact-flash-marker"
              />
            ) : null}
            {fallbackProjection.activeFragments.map((f) => (
              <circle
                key={f.id}
                cx={f.x}
                cy={f.y}
                r={2}
                fill="#FB923C"
                data-testid="fragment-dot"
              />
            ))}
            {fallbackProjection.renderState.intactSpacecraftVisible && fallbackProjection.priDot ? (
              <circle
                cx={fallbackProjection.priDot.x}
                cy={fallbackProjection.priDot.y}
                r={Math.min(10, 4 + visualScaleMultiplier * 0.15)}
                fill="#38BDF8"
                stroke="#040812"
                strokeWidth={1.5}
                data-testid="primary-spacecraft-marker"
              />
            ) : null}
            {fallbackProjection.renderState.intactSpacecraftVisible && fallbackProjection.secDot ? (
              <circle
                cx={fallbackProjection.secDot.x}
                cy={fallbackProjection.secDot.y}
                r={Math.min(10, 4 + visualScaleMultiplier * 0.15)}
                fill={scenario.mode === 'hypothetical_collision' ? '#EF4444' : '#FBBF24'}
                stroke="#040812"
                strokeWidth={1.5}
                data-testid="secondary-spacecraft-marker"
              />
            ) : null}
            {fallbackProjection.adjDot ? (
              <circle
                cx={fallbackProjection.adjDot.x}
                cy={fallbackProjection.adjDot.y}
                r={6}
                fill="#10B981"
                stroke="#040812"
                strokeWidth={1.5}
                data-testid="avoidance-spacecraft-marker"
              />
            ) : null}
          </svg>
        ) : null}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/10 px-3 py-1.5 text-[11px] text-slate-300">
          <span>
            3D Encounter Projection ({fallbackProjection?.renderState.phase ?? 'ready'} · Camera:{' '}
            {cameraMode} · Scale: {visualScaleMultiplier}x symbolic)
          </span>
          {fallbackProjection?.renderState.intactSpacecraftVisible ? (
            <span className="font-mono text-slate-200">
              Sep: {fallbackProjection.separationLabel}
            </span>
          ) : null}
        </div>
      </div>
    );
  }

  return (
    <div
      ref={containerRef}
      className="h-[360px] w-full overflow-hidden rounded-xl border border-[#0B1220]/15 bg-[#040812]"
      data-testid="encounter-3d-cesium"
    />
  );
}
