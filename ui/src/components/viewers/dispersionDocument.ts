/**
 * Input document of the shared `dispersion_chart` viewer (#17286), in metres.
 *
 * `carry_m` is downrange; `offline_m` is positive right of the target line.
 * Unknown keys (for example a yard field) and unknown versions are errors.
 */

export const DISPERSION_SCHEMA_VERSION = "dispersion-chart/1";

const POINT = ["carry_m", "offline_m"] as const;
const CENTER = ["center_carry_m", "center_offline_m"] as const;
const AXES = ["major_axis_m", "minor_axis_m", "angle_rad"] as const;
const ELLIPSE = [...CENTER, ...AXES] as const;

export type DispersionPoint = Record<(typeof POINT)[number], number>;
export type DispersionShot = DispersionPoint & { series?: string };
/** Axes are full lengths; the angle turns the major axis from carry to right. */
export type DispersionEllipse = Record<(typeof ELLIPSE)[number], number>;
export type DispersionDocument = {
  schema_version: typeof DISPERSION_SCHEMA_VERSION;
  shots: DispersionShot[];
  target?: DispersionPoint;
  ellipse?: DispersionEllipse;
};

const FIELDS = ["schema_version", "shots", "target", "ellipse"];

function fail(message: string): never {
  throw new TypeError(message);
}

/** Return the object at `path` if its keys are known and its numbers finite. */
function objectAt<T>(
  value: unknown,
  path: string,
  numeric: readonly string[],
  other: string[] = [],
): T {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    fail(`${path} must be an object`);
  }
  const known = [...numeric, ...other];
  const extra = Object.keys(value).find((key) => !known.includes(key));
  if (extra !== undefined) fail(`${path}.${extra} is not a known field`);
  const fields = value as Record<string, unknown>;
  const bad = numeric.find((key) => !Number.isFinite(fields[key]));
  if (bad !== undefined) fail(`${path}.${bad} must be a finite number`);
  return value as T;
}

function parseShot(value: unknown, index: number): DispersionShot {
  const path = `shots[${index}]`;
  type Raw = DispersionPoint & { series?: unknown };
  const { series, ...point } = objectAt<Raw>(value, path, POINT, ["series"]);
  if (series == null) return point;
  if (typeof series === "string" && series.trim()) return { ...point, series };
  return fail(`${path}.series must be a non-empty string`);
}

/**
 * Validate an untrusted document; optional fields may be absent or null.
 * Throws a TypeError naming the first offending field.
 */
export function parseDispersionDocument(value: unknown): DispersionDocument {
  const raw = objectAt<Record<string, unknown>>(value, "document", [], FIELDS);
  if (raw.schema_version !== DISPERSION_SCHEMA_VERSION) {
    fail(`schema_version must be "${DISPERSION_SCHEMA_VERSION}"`);
  }
  if (!Array.isArray(raw.shots)) fail("shots must be an array");
  const parsed: DispersionDocument = {
    schema_version: DISPERSION_SCHEMA_VERSION,
    shots: raw.shots.map(parseShot),
  };
  if (raw.target != null) parsed.target = objectAt(raw.target, "target", POINT);
  if (raw.ellipse != null) {
    const axes = objectAt<DispersionEllipse>(raw.ellipse, "ellipse", ELLIPSE);
    if (axes.minor_axis_m <= 0 || axes.minor_axis_m > axes.major_axis_m) {
      fail("ellipse.minor_axis_m must be positive and at most major_axis_m");
    }
    parsed.ellipse = axes;
  }
  return parsed;
}
