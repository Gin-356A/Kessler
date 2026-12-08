import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  getModelSpecForCategory,
  LOD_ICON_ENTER_METERS,
  LOD_ICON_EXIT_METERS,
  LOD_MODEL_ENTER_METERS,
  LOD_MODEL_EXIT_METERS,
  MAX_SIMULTANEOUS_3D_MODELS,
  resolveLabelPixelOffset,
  resolveObjectLodTier,
  selectEligibleModelIds,
} from '@/lib/hybrid3d';

describe('Hybrid 3D Spacecraft Visualization LOD & Assets', () => {
  it('maps ISS and Starlink to local lightweight glTF 2.0 GLB assets and excludes debris', () => {
    const issSpec = getModelSpecForCategory('iss');
    const slSpec = getModelSpecForCategory('starlink');
    const debSpec = getModelSpecForCategory('debris');

    expect(issSpec?.url).toBe('/models/iss.glb');
    expect(slSpec?.url).toBe('/models/starlink.glb');
    expect(debSpec).toBeNull();

    const publicDir = path.resolve(process.cwd(), 'public');
    for (const rel of ['models/iss.glb', 'models/starlink.glb']) {
      const fullPath = path.join(publicDir, rel);
      expect(fs.existsSync(fullPath)).toBe(true);
      const buf = fs.readFileSync(fullPath);
      expect(buf.toString('ascii', 0, 4)).toBe('glTF');
      expect(buf.readUInt32LE(4)).toBe(2);
      expect(buf.readUInt32LE(8)).toBe(buf.length);
      expect(buf.length).toBeLessThan(250 * 1024);
    }
  });

  it('keeps debris as lightweight points at all distances and views', () => {
    expect(
      resolveObjectLodTier({
        category: 'debris',
        isSelected: false,
        isSecondary: false,
        cameraDistanceMeters: 500_000,
        modelAllowed: false,
        modelReady: false,
        modelFailed: false,
        viewVariant: 'observatory',
      }),
    ).toBe('point');

    expect(
      resolveObjectLodTier({
        category: 'debris',
        isSelected: true,
        isSecondary: false,
        cameraDistanceMeters: 500_000,
        modelAllowed: true,
        modelReady: true,
        modelFailed: false,
        viewVariant: 'observatory',
      }),
    ).toBe('point');
  });

  it('transitions non-selected spacecraft between Level 1 points and Level 2 billboards with hysteresis', () => {
    // Far global view -> point
    expect(
      resolveObjectLodTier({
        category: 'starlink',
        isSelected: false,
        isSecondary: false,
        cameraDistanceMeters: LOD_ICON_ENTER_METERS + 500_000,
        modelAllowed: false,
        modelReady: false,
        modelFailed: false,
        viewVariant: 'observatory',
      }),
    ).toBe('point');

    // Intermediate/near view -> billboard
    expect(
      resolveObjectLodTier({
        category: 'starlink',
        isSelected: false,
        isSecondary: false,
        cameraDistanceMeters: LOD_ICON_ENTER_METERS - 100_000,
        previousTier: 'point',
        modelAllowed: false,
        modelReady: false,
        modelFailed: false,
        viewVariant: 'observatory',
      }),
    ).toBe('billboard');

    // Hysteresis band: stays billboard until > LOD_ICON_EXIT_METERS
    expect(
      resolveObjectLodTier({
        category: 'starlink',
        isSelected: false,
        isSecondary: false,
        cameraDistanceMeters: (LOD_ICON_ENTER_METERS + LOD_ICON_EXIT_METERS) / 2,
        previousTier: 'billboard',
        modelAllowed: false,
        modelReady: false,
        modelFailed: false,
        viewVariant: 'observatory',
      }),
    ).toBe('billboard');

    expect(
      resolveObjectLodTier({
        category: 'starlink',
        isSelected: false,
        isSecondary: false,
        cameraDistanceMeters: LOD_ICON_EXIT_METERS + 100_000,
        previousTier: 'billboard',
        modelAllowed: false,
        modelReady: false,
        modelFailed: false,
        viewVariant: 'observatory',
      }),
    ).toBe('point');
  });

  it('activates Level 3 3D models only when ready, falling back to billboard on loading or failure', () => {
    // While model is still loading -> keeps billboard visible
    expect(
      resolveObjectLodTier({
        category: 'iss',
        isSelected: true,
        isSecondary: false,
        cameraDistanceMeters: LOD_MODEL_ENTER_METERS - 500_000,
        modelAllowed: true,
        modelReady: false,
        modelFailed: false,
        viewVariant: 'observatory',
      }),
    ).toBe('billboard');

    // Once model is ready -> switches exclusively to model
    expect(
      resolveObjectLodTier({
        category: 'iss',
        isSelected: true,
        isSecondary: false,
        cameraDistanceMeters: LOD_MODEL_ENTER_METERS - 500_000,
        modelAllowed: true,
        modelReady: true,
        modelFailed: false,
        viewVariant: 'observatory',
      }),
    ).toBe('model');

    // Hysteresis keeps model inside LOD_MODEL_EXIT_METERS
    expect(
      resolveObjectLodTier({
        category: 'iss',
        isSelected: true,
        isSecondary: false,
        cameraDistanceMeters: (LOD_MODEL_ENTER_METERS + LOD_MODEL_EXIT_METERS) / 2,
        previousTier: 'model',
        modelAllowed: true,
        modelReady: true,
        modelFailed: false,
        viewVariant: 'observatory',
      }),
    ).toBe('model');

    // Model failure -> graceful fallback to billboard
    expect(
      resolveObjectLodTier({
        category: 'iss',
        isSelected: true,
        isSecondary: false,
        cameraDistanceMeters: 1_500_000,
        modelAllowed: true,
        modelReady: false,
        modelFailed: true,
        viewVariant: 'observatory',
      }),
    ).toBe('billboard');
  });

  it('caps simultaneous 3D models at MAX_SIMULTANEOUS_3D_MODELS (2) prioritizing selected then secondary', () => {
    const chosen = selectEligibleModelIds(
      [
        { noradId: 10001, category: 'starlink', isSelected: false, isSecondary: false, cameraDistanceMeters: 1_000_000 },
        { noradId: 40001, category: 'starlink', isSelected: false, isSecondary: true, cameraDistanceMeters: 2_500_000 },
        { noradId: 25544, category: 'iss', isSelected: true, isSecondary: false, cameraDistanceMeters: 2_700_000 },
        { noradId: 90001, category: 'debris', isSelected: true, isSecondary: false, cameraDistanceMeters: 1_000_000 },
      ],
      MAX_SIMULTANEOUS_3D_MODELS,
    );
    expect(chosen).toEqual([25544, 40001]);
    expect(chosen.length).toBeLessThanOrEqual(2);
  });

  it('computes larger screen-space label offsets for Level 3 3D models to prevent overlap', () => {
    const issModel = resolveLabelPixelOffset('model', 'iss', true, false);
    const issBb = resolveLabelPixelOffset('billboard', 'iss', true, false);
    const slModel = resolveLabelPixelOffset('model', 'starlink', true, false);
    const partnerModel = resolveLabelPixelOffset('model', 'starlink', false, true);

    expect(issModel.x).toBeGreaterThan(issBb.x);
    expect(slModel.x).toBeGreaterThan(35);
    expect(partnerModel.y).toBeLessThan(0);
    expect(issModel.y).toBeGreaterThan(0);
  });
});
