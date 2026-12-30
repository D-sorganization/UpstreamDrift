/**
 * Input document of the shared `kinematics_3d` viewer (#17292), in metres.
 *
 * Every frame holds one `[x, y, z]` per joint, in joint order. Unknown keys and
 * versions, non-finite numbers and broken joint trees are errors, not guesses.
 */

export const KINEMATICS_SCHEMA_VERSION = "kinematics-3d/1";

export type Point = [number, number, number];
export type KinematicsDocument = {
  schema_version: typeof KINEMATICS_SCHEMA_VERSION;
  frame_rate_hz: number;
  up_axis: "y" | "z";
  joints: { name: string; parent: string | null }[];
  frames: Point[][];
};

const POSE_FIELDS = ["up_axis", "joints", "frames"];
const FIELDS = ["schema_version", "frame_rate_hz", ...POSE_FIELDS];

function check(ok: boolean, message: string): asserts ok {
  if (!ok) throw new TypeError(message);
}

function objectAt(value: unknown, path: string, known: string[]) {
  const isObject = typeof value === "object" && !Array.isArray(value);
  check(isObject && value !== null, `${path} must be an object`);
  const extra = Object.keys(value).find((key) => !known.includes(key));
  check(extra === undefined, `${path}.${extra} is not a known field`);
  return value as Record<string, unknown>;
}

function listAt(value: unknown, path: string): unknown[] {
  check(Array.isArray(value), `${path} must be an array`);
  return value;
}

/** Validate parent links without traversing or copying any position samples. */
export function parseJoints(value: unknown): KinematicsDocument["joints"] {
  const parents = new Map<unknown, unknown>();
  listAt(value, "joints").forEach((item, index) => {
    const path = `joints[${index}]`;
    const { name, parent } = objectAt(item, path, ["name", "parent"]);
    const named = typeof name === "string" && name.trim() !== "";
    check(named, `${path}.name must be a non-blank string`);
    check(!parents.has(name), `${path}.name repeats "${name}"`);
    parents.set(name, parent);
  });
  return Array.from(parents, ([name, parent], index) => {
    const path = `joints[${index}].parent`;
    const known = parent === null || parents.has(parent);
    check(known, `${path} must be null or a joint name`);
    for (let up = parent, steps = 0; up != null; up = parents.get(up)) {
      check(steps++ < parents.size, `${path} leads into a cycle`);
    }
    return { name, parent } as KinematicsDocument["joints"][number];
  });
}

/** Validate an untrusted document; a TypeError names the first bad field. */
export function parseKinematicsDocument(value: unknown): KinematicsDocument {
  const raw = objectAt(value, "document", FIELDS);
  const known = raw.schema_version === KINEMATICS_SCHEMA_VERSION;
  check(known, `schema_version must be "${KINEMATICS_SCHEMA_VERSION}"`);
  const { frame_rate_hz: rate, up_axis: up } = raw;
  const positive = Number.isFinite(rate) && Number(rate) > 0;
  check(positive, "frame_rate_hz must be a finite number above zero");
  check(up === "y" || up === "z", 'up_axis must be "y" or "z"');
  const joints = parseJoints(raw.joints);
  const frames = listAt(raw.frames, "frames").map((item, index) => {
    const path = `frames[${index}]`;
    const points = listAt(item, path);
    check(points.length === joints.length, `${path} must match the joint list`);
    return points.map((point, joint) => {
      const values = listAt(point, `${path}[${joint}]`);
      const valid = values.length === 3 && values.every(Number.isFinite);
      check(valid, `${path}[${joint}] must be three finite numbers`);
      return values;
    });
  });
  return { ...raw, joints, frames } as KinematicsDocument;
}

/**
 * Map a clip of at least one point into the scene, whose camera is fixed: y up,
 * with one floor, centre and scale for all frames, so travel stays visible.
 */
export function fitToScene({ frames, up_axis }: KinematicsDocument) {
  const toYUp = ([x, y, z]: Point): Point =>
    up_axis === "y" ? [x, y, z] : [x, z, -y]; // A rotation, not a mirror.
  const points = frames.flat().map(toYUp);
  const [x, y, z] = [0, 1, 2].map((axis) => {
    const values = points.map((point) => point[axis]);
    const low = values.reduce((a, b) => Math.min(a, b));
    return { low, size: values.reduce((a, b) => Math.max(a, b)) - low };
  });
  const origin = [x.low + x.size / 2, y.low, z.low + z.size / 2];
  // 0.95 units tall or 1.35 wide fills the view; a single point has no extent.
  const scale = 0.95 / (Math.max(y.size, 0.7 * x.size, 0.7 * z.size) || 1);
  return (point: Point) =>
    toYUp(point).map((v, axis) => (v - origin[axis]) * scale) as Point;
}
