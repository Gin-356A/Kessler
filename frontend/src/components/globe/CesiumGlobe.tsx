import { useEffect, useRef, useState } from 'react';
import {
  buildModuleUrl,
  Cartesian2,
  Cartesian3,
  Color,
  EllipsoidTerrainProvider,
  HeadingPitchRange,
  HorizontalOrigin,
  LabelCollection,
  LabelStyle,
  NearFarScalar,
  PointPrimitive,
  PointPrimitiveCollection,
  PolylineCollection,
  ScreenSpaceEventHandler,
  ScreenSpaceEventType,
  TileMapServiceImageryProvider,
  VerticalOrigin,
  Viewer,
} from 'cesium';
import { AlertTriangle } from 'lucide-react';
import {
  interpolateTrajectorySample,
  segmentTrajectoryForGlobe,
  toCesiumDegreesPoint,
} from '@/lib/coordinates';
import { useMissionControl } from '@/state/missionControlContext';
import type { OrbitPredictionResponse, OrbitalPosition, SatelliteCategory } from '@/types/api';

interface CesiumGlobeProps {
  positions: readonly OrbitalPosition[];
  trajectory: OrbitPredictionResponse | undefined;
}

const CATEGORY_COLORS: Record<SatelliteCategory, Color> = {
  iss: Color.fromCssColorString('#22d3ee'),
  starlink: Color.fromCssColorString('#60a5fa'),
  debris: Color.fromCssColorString('#f59e0b'),
};

const DEFAULT_HOME_DESTINATION = Cartesian3.fromDegrees(15, 20, 26_500_000);

function detectWebGLSupport(): boolean {
  try {
    const canvas = document.createElement('canvas');
    return Boolean(canvas.getContext('webgl2') || canvas.getContext('webgl'));
  } catch {
    return false;
  }
}

export function CesiumGlobe({ positions, trajectory }: CesiumGlobeProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<Viewer | null>(null);
  const pointsRef = useRef<PointPrimitiveCollection | null>(null);
  const labelsRef = useRef<LabelCollection | null>(null);
  const polylinesRef = useRef<PolylineCollection | null>(null);
  const pointMapRef = useRef<Map<number, PointPrimitive>>(new Map());
  const selectRef = useRef<(noradId: number | null) => void>(() => {});

  const [webglError, setWebglError] = useState<string | null>(() =>
    detectWebGLSupport() ? null : 'WebGL is unavailable in this browser or graphics context.',
  );

  const {
    selectedNoradId,
    selectSatellite,
    categoryVisibility,
    showLabels,
    showTrajectory,
    trackSelected,
    cameraResetCounter,
    clockMode,
    simulationTimeMs,
  } = useMissionControl();

  selectRef.current = selectSatellite;

  useEffect(() => {
    const container = containerRef.current;
    if (!container || webglError) return undefined;

    let destroyed = false;
    let viewer: Viewer | null = null;
    let handler: ScreenSpaceEventHandler | null = null;
    let resizeObserver: ResizeObserver | null = null;

    const onContextLost = (ev: Event) => {
      ev.preventDefault();
      setWebglError('WebGL graphics context was lost. Telemetry and catalog remain accessible.');
    };

    try {
      viewer = new Viewer(container, {
        baseLayer: false,
        terrainProvider: new EllipsoidTerrainProvider(),
        animation: false,
        timeline: false,
        baseLayerPicker: false,
        geocoder: false,
        homeButton: false,
        infoBox: false,
        navigationHelpButton: false,
        sceneModePicker: false,
        selectionIndicator: false,
        fullscreenButton: false,
        vrButton: false,
        shouldAnimate: false,
        requestRenderMode: true,
        maximumRenderTimeChange: Number.POSITIVE_INFINITY,
        skyBox: false,
        skyAtmosphere: false,
      });

      if (destroyed) {
        viewer.destroy();
        return undefined;
      }

      const scene = viewer.scene;
      scene.backgroundColor = Color.fromCssColorString('#050914');
      scene.globe.baseColor = Color.fromCssColorString('#0a1529');
      scene.globe.enableLighting = false;
      scene.globe.depthTestAgainstTerrain = false;
      scene.globe.showGroundAtmosphere = false;

      const points = scene.primitives.add(new PointPrimitiveCollection());
      const labels = scene.primitives.add(new LabelCollection());
      const polylines = scene.primitives.add(new PolylineCollection());

      viewerRef.current = viewer;
      pointsRef.current = points;
      labelsRef.current = labels;
      polylinesRef.current = polylines;
      pointMapRef.current.clear();

      viewer.camera.setView({ destination: DEFAULT_HOME_DESTINATION });

      TileMapServiceImageryProvider.fromUrl(buildModuleUrl('Assets/Textures/NaturalEarthII'))
        .then((provider) => {
          if (destroyed || !viewer || viewer.isDestroyed()) return;
          viewer.imageryLayers.addImageryProvider(provider);
          viewer.scene.requestRender();
        })
        .catch(() => {
          if (!destroyed && viewer && !viewer.isDestroyed()) {
            viewer.scene.requestRender();
          }
        });

      handler = new ScreenSpaceEventHandler(scene.canvas);
      handler.setInputAction((movement: { position: Cartesian2 }) => {
        if (!viewer || viewer.isDestroyed()) return;
        const picked = viewer.scene.pick(movement.position);
        if (picked && typeof picked === 'object' && 'primitive' in picked) {
          const prim = (picked as { primitive?: { id?: unknown } }).primitive;
          if (prim && typeof prim.id === 'number') {
            selectRef.current(prim.id);
            return;
          }
        }
      }, ScreenSpaceEventType.LEFT_CLICK);

      scene.canvas.addEventListener('webglcontextlost', onContextLost);

      resizeObserver = new ResizeObserver(() => {
        if (viewer && !viewer.isDestroyed()) {
          viewer.resize();
          viewer.scene.requestRender();
        }
      });
      resizeObserver.observe(container);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to initialize CesiumJS 3D globe.';
      setWebglError(msg);
      if (viewer && !viewer.isDestroyed()) {
        viewer.destroy();
      }
      return undefined;
    }

    return () => {
      destroyed = true;
      resizeObserver?.disconnect();
      if (handler && !handler.isDestroyed()) {
        handler.destroy();
      }
      if (viewer && !viewer.isDestroyed()) {
        viewer.scene.canvas.removeEventListener('webglcontextlost', onContextLost);
        viewer.destroy();
      }
      viewerRef.current = null;
      pointsRef.current = null;
      labelsRef.current = null;
      polylinesRef.current = null;
      pointMapRef.current.clear();
    };
  }, [webglError]);

  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || viewer.isDestroyed() || cameraResetCounter === 0) return;
    viewer.camera.flyTo({
      destination: DEFAULT_HOME_DESTINATION,
      duration: 0.6,
    });
    viewer.scene.requestRender();
  }, [cameraResetCounter]);

  useEffect(() => {
    const viewer = viewerRef.current;
    const points = pointsRef.current;
    const labels = labelsRef.current;
    if (!viewer || viewer.isDestroyed() || !points || !labels) return;

    const pointMap = pointMapRef.current;
    const activeIds = new Set<number>();

    const playbackOverride =
      clockMode === 'playback' && trajectory && trajectory.norad_cat_id === selectedNoradId
        ? interpolateTrajectorySample(trajectory.trajectory, simulationTimeMs, trajectory.step_seconds)
        : null;

    let selectedCartesian: Cartesian3 | null = null;
    labels.removeAll();

    for (const item of positions) {
      if (!categoryVisibility[item.category]) continue;
      const isSelected = item.norad_cat_id === selectedNoradId;
      const geo = isSelected && playbackOverride ? playbackOverride.geographic : item.geographic;
      const pt = toCesiumDegreesPoint(geo);
      if (!pt) continue;

      const cart = Cartesian3.fromDegrees(pt.longitudeDeg, pt.latitudeDeg, pt.altitudeMeters);
      activeIds.add(item.norad_cat_id);

      if (isSelected) {
        selectedCartesian = cart;
      }

      const color = CATEGORY_COLORS[item.category];
      const pixelSize = isSelected ? 12 : item.category === 'iss' ? 9 : 4.5;
      const outlineWidth = isSelected ? 2 : item.category === 'iss' ? 1 : 0;
      const outlineColor = isSelected ? Color.WHITE : Color.fromCssColorString('#050914');

      let existing = pointMap.get(item.norad_cat_id);
      if (!existing) {
        existing = points.add({
          id: item.norad_cat_id,
          position: cart,
          color,
          pixelSize,
          outlineWidth,
          outlineColor,
          scaleByDistance: new NearFarScalar(500_000, 1.15, 40_000_000, 0.75),
        });
        pointMap.set(item.norad_cat_id, existing);
      } else {
        existing.position = cart;
        existing.color = color;
        existing.pixelSize = pixelSize;
        existing.outlineWidth = outlineWidth;
        existing.outlineColor = outlineColor;
      }

      if (showLabels && (isSelected || item.category === 'iss')) {
        labels.add({
          id: item.norad_cat_id,
          position: cart,
          text: `${item.object_name} (${item.norad_cat_id})`,
          font: isSelected ? '600 12px Inter, sans-serif' : '500 11px Inter, sans-serif',
          fillColor: isSelected ? Color.fromCssColorString('#ecfeff') : Color.fromCssColorString('#a5f3fc'),
          outlineColor: Color.fromCssColorString('#050914'),
          outlineWidth: 3,
          style: LabelStyle.FILL_AND_OUTLINE,
          horizontalOrigin: HorizontalOrigin.LEFT,
          verticalOrigin: VerticalOrigin.CENTER,
          pixelOffset: new Cartesian2(10, 0),
          disableDepthTestDistance: 0,
        });
      }
    }

    for (const [id, prim] of pointMap.entries()) {
      if (!activeIds.has(id)) {
        points.remove(prim);
        pointMap.delete(id);
      }
    }

    if (trackSelected && selectedCartesian) {
      viewer.camera.lookAt(selectedCartesian, new HeadingPitchRange(0, -0.6, 2_600_000));
    }

    viewer.scene.requestRender();
  }, [positions, categoryVisibility, selectedNoradId, showLabels, trackSelected, clockMode, simulationTimeMs, trajectory]);

  useEffect(() => {
    const viewer = viewerRef.current;
    const polylines = polylinesRef.current;
    if (!viewer || viewer.isDestroyed() || !polylines) return;

    polylines.removeAll();
    if (showTrajectory && trajectory && trajectory.norad_cat_id === selectedNoradId) {
      const segments = segmentTrajectoryForGlobe(trajectory.trajectory, trajectory.step_seconds);
      for (const seg of segments) {
        const coords = seg.map((pt) => Cartesian3.fromDegrees(pt.longitudeDeg, pt.latitudeDeg, pt.altitudeMeters));
        polylines.add({
          positions: coords,
          width: 2,
          material: undefined,
        });
      }
      for (let i = 0; i < polylines.length; i += 1) {
        const line = polylines.get(i);
        if (line.material) {
          line.material.uniforms.color = Color.fromCssColorString('#22d3ee').withAlpha(0.75);
        }
      }
    }
    viewer.scene.requestRender();
  }, [trajectory, selectedNoradId, showTrajectory]);

  if (webglError) {
    return (
      <div
        role="alert"
        className="flex flex-1 flex-col items-center justify-center bg-[#050914] p-6 text-center space-y-3"
      >
        <AlertTriangle className="h-8 w-8 text-amber-400" aria-hidden="true" />
        <div className="max-w-md space-y-1">
          <h2 className="text-sm font-semibold text-slate-100">3D Globe Rendering Unavailable</h2>
          <p className="text-xs text-slate-400">{webglError}</p>
          <p className="text-xs text-slate-400">
            Use the catalog list and telemetry panels to inspect authoritative orbital data.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="relative flex-1 min-w-0 min-h-64 bg-[#050914]">
      <div ref={containerRef} className="h-full w-full" aria-label="Interactive 3D Earth visualization" />
      <div className="pointer-events-none absolute bottom-2 left-2 rounded border border-slate-800/80 bg-[#070d1d]/85 px-2 py-1 text-[10px] text-slate-400">
        Imagery: Natural Earth II (bundled offline) · Datum: WGS84 Ellipsoid
      </div>
    </div>
  );
}
