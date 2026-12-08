import type { SatelliteCategory } from '@/types/api';

export type LodRepresentationTier = 'point' | 'billboard' | 'model';

export const LOD_ICON_ENTER_METERS = 6_500_000;
export const LOD_ICON_EXIT_METERS = 7_300_000;
export const LOD_MODEL_ENTER_METERS = 3_400_000;
export const LOD_MODEL_EXIT_METERS = 4_000_000;
export const MAX_SIMULTANEOUS_3D_MODELS = 2;

export interface SpacecraftModelSpec {
  url: string;
  minimumPixelSize: number;
  maximumScale: number;
  baseScale: number;
  provenance: string;
}

export const SPACECRAFT_MODEL_SPECS: Record<'iss' | 'starlink', SpacecraftModelSpec> = {
  iss: {
    url: '/models/iss.glb',
    minimumPixelSize: 64,
    // Unit-normalized ~3.6m span; capped at 10,000x (~18 km half-span) so it never intersects Earth
    maximumScale: 10_000,
    baseScale: 2_500,
    provenance: 'Original Kessler procedural glTF 2.0 asset (representative symbolic geometry)',
  },
  starlink: {
    url: '/models/starlink.glb',
    minimumPixelSize: 52,
    maximumScale: 8_000,
    baseScale: 2_000,
    provenance: 'Original Kessler procedural glTF 2.0 asset (representative symbolic geometry)',
  },
};

export function getModelSpecForCategory(category: SatelliteCategory): SpacecraftModelSpec | null {
  if (category === 'iss') return SPACECRAFT_MODEL_SPECS.iss;
  if (category === 'starlink') return SPACECRAFT_MODEL_SPECS.starlink;
  return null;
}

export interface ResolveLodInput {
  category: SatelliteCategory;
  isSelected: boolean;
  isSecondary: boolean;
  cameraDistanceMeters: number;
  previousTier?: LodRepresentationTier;
  modelAllowed: boolean;
  modelReady: boolean;
  modelFailed: boolean;
  viewVariant: string;
}

/**
 * Pure, hysteresis-protected 3-level LOD decision function.
 * Guarantees exclusive representation ('point' | 'billboard' | 'model') and
 * keeps point/billboard visible until a 3D model is actually ready.
 */
export function resolveObjectLodTier(input: ResolveLodInput): LodRepresentationTier {
  const {
    category,
    isSelected,
    isSecondary,
    cameraDistanceMeters,
    previousTier,
    modelAllowed,
    modelReady,
    modelFailed,
    viewVariant,
  } = input;

  // Debris always remains a lightweight point marker (no billboards or 3D models)
  if (category === 'debris') {
    return 'point';
  }

  // Landing/compact views stay lightweight unless explicitly focused
  if (viewVariant === 'landing') {
    return 'point';
  }

  // Level 3: Selected or tracked spacecraft (ISS / Starlink) within close camera distance
  if ((isSelected || isSecondary) && modelAllowed) {
    const wantsModel =
      previousTier === 'model'
        ? cameraDistanceMeters <= LOD_MODEL_EXIT_METERS
        : cameraDistanceMeters <= LOD_MODEL_ENTER_METERS;
    if (wantsModel && modelReady && !modelFailed) {
      return 'model';
    }
    // Fallback to recognizable spacecraft icon while model loads, if failed, or at mid-range
    return 'billboard';
  }

  // Selected/secondary in compact/encounter/maneuver views without 3D slot -> icon
  if (isSelected || isSecondary) {
    return 'billboard';
  }

  // Level 2: Non-selected ISS & Starlink switch to icons inside intermediate range
  const wantsIcon =
    previousTier === 'billboard'
      ? cameraDistanceMeters <= LOD_ICON_EXIT_METERS
      : cameraDistanceMeters <= LOD_ICON_ENTER_METERS;
  return wantsIcon ? 'billboard' : 'point';
}

export interface ModelSlotCandidate {
  noradId: number;
  category: SatelliteCategory;
  isSelected: boolean;
  isSecondary: boolean;
  cameraDistanceMeters: number;
}

/**
 * Select up to MAX_SIMULTANEOUS_3D_MODELS eligible spacecraft NORAD IDs
 * (selected prioritized first, then secondary).
 */
export function selectEligibleModelIds(
  candidates: readonly ModelSlotCandidate[],
  maxModels: number = MAX_SIMULTANEOUS_3D_MODELS,
): number[] {
  const eligible = candidates.filter(
    (c) =>
      (c.isSelected || c.isSecondary) &&
      getModelSpecForCategory(c.category) !== null &&
      c.cameraDistanceMeters <= LOD_MODEL_EXIT_METERS,
  );
  eligible.sort((a, b) => {
    if (a.isSelected !== b.isSelected) return a.isSelected ? -1 : 1;
    if (a.isSecondary !== b.isSecondary) return a.isSecondary ? -1 : 1;
    return a.cameraDistanceMeters - b.cameraDistanceMeters;
  });
  return eligible.slice(0, Math.max(0, maxModels)).map((c) => c.noradId);
}

export type HybridIconKey = 'iss' | 'starlink' | 'selected' | 'partner';

function renderCanvas(size: number, draw: (ctx: CanvasRenderingContext2D, s: number) => void): string {
  if (typeof document === 'undefined') return '';
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';
  draw(ctx, size);
  return canvas.toDataURL('image/png');
}

export function createHybridSpacecraftAtlas(): Record<HybridIconKey, string> {
  const iss = renderCanvas(48, (ctx, s) => {
    const c = s / 2;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    // White halo
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(6, c);
    ctx.lineTo(s - 6, c);
    ctx.moveTo(c, 11);
    ctx.lineTo(c, s - 11);
    ctx.stroke();

    // Solar wings (4 port, 4 starboard)
    ctx.fillStyle = '#1E3A5F';
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 1.4;
    for (const x of [9, 14, 30, 35]) {
      ctx.fillRect(x, 9, 4, 12);
      ctx.strokeRect(x, 9, 4, 12);
      ctx.fillRect(x, 27, 4, 12);
      ctx.strokeRect(x, 27, 4, 12);
    }

    // Truss & core modules
    ctx.strokeStyle = '#946200';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(7, c);
    ctx.lineTo(s - 7, c);
    ctx.stroke();

    ctx.fillStyle = '#946200';
    ctx.fillRect(c - 3, 13, 6, 22);
  });

  const starlink = renderCanvas(44, (ctx) => {
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // Angled extended solar wing (photovoltaic blue + crisp white halo)
    ctx.beginPath();
    ctx.moveTo(20, 14);
    ctx.lineTo(39, 9);
    ctx.lineTo(39, 25);
    ctx.lineTo(20, 29);
    ctx.closePath();
    ctx.fillStyle = '#16335B';
    ctx.fill();
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 2.0;
    ctx.stroke();

    // Solar wing cell ribs
    ctx.strokeStyle = '#93C5FD';
    ctx.lineWidth = 1.0;
    ctx.beginPath();
    ctx.moveTo(26.5, 12.2);
    ctx.lineTo(26.5, 27.5);
    ctx.moveTo(33, 10.6);
    ctx.lineTo(33, 26.2);
    ctx.stroke();

    // Deployment boom
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 3.2;
    ctx.beginPath();
    ctx.moveTo(15, 23);
    ctx.lineTo(20, 21.5);
    ctx.stroke();
    ctx.strokeStyle = '#2F4BC0';
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // Slim angled flat-panel spacecraft chassis
    ctx.beginPath();
    ctx.moveTo(5, 24);
    ctx.lineTo(15, 19);
    ctx.lineTo(18, 25);
    ctx.lineTo(8, 30);
    ctx.closePath();
    ctx.fillStyle = '#2F4BC0';
    ctx.fill();
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 2.0;
    ctx.stroke();
  });

  const selected = renderCanvas(44, (ctx, s) => {
    const c = s / 2;
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.arc(c, c, 14, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = '#946200';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(c, c, 14, 0, Math.PI * 2);
    ctx.stroke();

    ctx.fillStyle = '#946200';
    ctx.beginPath();
    ctx.arc(c, c, 4.5, 0, Math.PI * 2);
    ctx.fill();
  });

  const partner = renderCanvas(44, (ctx, s) => {
    const c = s / 2;
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.arc(c, c, 13, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = '#C81E4B';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(c, c, 13, 0, Math.PI * 2);
    ctx.stroke();

    ctx.fillStyle = '#C81E4B';
    ctx.beginPath();
    ctx.arc(c, c, 4.5, 0, Math.PI * 2);
    ctx.fill();
  });

  return { iss, starlink, selected, partner };
}

/**
 * Compute screen-space label pixel offset so labels never overlap Level 3 3D models,
 * Level 2 spacecraft icons, or Level 1 point markers.
 */
export function resolveLabelPixelOffset(
  tier: LodRepresentationTier,
  category: SatelliteCategory,
  isSelected: boolean,
  isSecondary: boolean,
): { x: number; y: number } {
  if (tier === 'model') {
    const spec = getModelSpecForCategory(category);
    const halfPx = spec ? Math.ceil(spec.minimumPixelSize * 0.58) : 34;
    return {
      x: halfPx + 12,
      y: isSecondary ? -26 : 22,
    };
  }
  if (tier === 'billboard') {
    return {
      x: 20,
      y: isSecondary ? -18 : isSelected ? 16 : 0,
    };
  }
  return {
    x: 14,
    y: isSecondary ? -14 : isSelected ? 12 : 0,
  };
}
