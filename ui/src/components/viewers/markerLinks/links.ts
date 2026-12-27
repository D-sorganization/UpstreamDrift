import { parseJoints, type KinematicsDocument } from "../kinematicsDocument";

export type Joints = KinematicsDocument["joints"];
const VERSION = "marker-links/1";

/** Edit a validated graph without mutating the capture or accepting a cycle. */
export function changeLink(joints: Joints, name: string, parent: string | null) {
  if (!joints.some((joint) => joint.name === name)) throw new TypeError("Unknown marker");
  const parents = new Map(joints.map((joint) => [joint.name, joint.parent]));
  for (let up: string | null | undefined = parent; up; up = parents.get(up))
    if (up === name) throw new TypeError(`${name} cannot connect to ${parent}. The lines would form a cycle.`);
  return parseJoints(joints.map((joint) => joint.name === name ? { name, parent } : joint));
}

/** Save the drawing only. Marker labels can still contain sensitive information. */
export function linksJson(joints: Joints) {
  return JSON.stringify({ schema_version: VERSION, joints: parseJoints(joints) });
}

/** Require an exact set of names and always preserve destination column order. */
export function readLinks(json: string, current: Joints) {
  const raw = JSON.parse(json);
  if (raw?.schema_version !== VERSION || Object.keys(raw).length !== 2 ||
      !Object.keys(raw).includes("joints") || !Array.isArray(raw.joints)) {
    throw new TypeError("Expected a marker-links/1 template");
  }
  const mismatch = "Template must match every marker name exactly";
  if (raw.joints.length !== current.length) throw new TypeError(mismatch);
  const byName = new Map(parseJoints(raw.joints).map((joint) => [joint.name, joint]));
  return current.map(({ name }) => {
    const joint = byName.get(name);
    if (!joint) throw new TypeError(mismatch);
    return joint;
  });
}
