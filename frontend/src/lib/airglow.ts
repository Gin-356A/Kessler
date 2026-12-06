/**
 * Single authoritative Kessler Daylight Design System tokens.
 * Strict white/pale frosted Daylight palette across all UI, charts, instruments, and CesiumJS 3D globe.
 */
export const DAYLIGHT = {
  bg: '#FFFFFF',
  surface: '#F3F5F9',
  text: '#0B1220',
  secondary: '#3B4558',
  primaryAction: '#0B7A5C',
  primaryActionHover: '#09644B',
  gold: '#946200',
  cobalt: '#2F4BC0',
  debris: '#C2410C',
  critical: '#C81E4B',
  earthOcean: '#DCE6F2',
  hairline: 'rgba(11, 18, 32, 0.14)',
  hairlineSoft: 'rgba(11, 18, 32, 0.08)',
  surfaceGlassNav: 'rgba(243, 245, 249, 0.78)',
  surfaceGlassPanel: 'rgba(243, 245, 249, 0.74)',
  surfaceGlassDense: 'rgba(243, 245, 249, 0.90)',
  surfaceGlassPopover: 'rgba(243, 245, 249, 0.94)',
} as const;

/**
 * Aliased as AIRGLOW so shared consumers read a single Daylight token table with zero hard-coded hex values.
 */
export const AIRGLOW = {
  bg: DAYLIGHT.bg,
  panel: DAYLIGHT.surface,
  panelRgbaNav: DAYLIGHT.surfaceGlassNav,
  panelRgbaSurface: DAYLIGHT.surfaceGlassPanel,
  panelRgbaDense: DAYLIGHT.surfaceGlassDense,
  panelRgbaPopover: DAYLIGHT.surfaceGlassPopover,
  text: DAYLIGHT.text,
  muted: DAYLIGHT.secondary,
  mint: DAYLIGHT.primaryAction,
  amber: DAYLIGHT.gold,
  periwinkle: DAYLIGHT.cobalt,
  coral: DAYLIGHT.debris,
  rose: DAYLIGHT.critical,
  hairline: DAYLIGHT.hairline,
  hairlineSoft: DAYLIGHT.hairlineSoft,
} as const;

export const AIRGLOW_CATEGORY = {
  iss: {
    color: DAYLIGHT.gold,
    label: 'ISS',
    shape: 'circle',
  },
  starlink: {
    color: DAYLIGHT.cobalt,
    label: 'Starlink',
    shape: 'triangle',
  },
  debris: {
    color: DAYLIGHT.debris,
    label: 'Debris',
    shape: 'cross',
  },
} as const;

export const AIRGLOW_RISK = {
  LOW: {
    color: DAYLIGHT.cobalt,
    label: 'LOW',
  },
  MODERATE: {
    color: DAYLIGHT.gold,
    label: 'MODERATE',
  },
  HIGH: {
    color: DAYLIGHT.debris,
    label: 'HIGH',
  },
  CRITICAL: {
    color: DAYLIGHT.critical,
    label: 'CRITICAL',
  },
} as const;
