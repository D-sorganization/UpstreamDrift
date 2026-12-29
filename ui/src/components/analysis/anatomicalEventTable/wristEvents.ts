import {
  EVENT_TABLE_SCHEMA_ID,
  type AnatomicalEventRow,
  type AnatomicalEventTableDocument as Document,
} from "./eventTableView";

export const roles = ["lead", "trail"] as const;
export type Role = (typeof roles)[number];
type Snapshot = { name: string; time_s: number; frame: number } & Partial<
  Record<Role, AnatomicalEventRow>
>;

function family(doc: Document, id: string) {
  const events: Snapshot[] = Object.entries(doc.events).map(([name, event]) => ({
    name,
    frame: event.frame,
    time_s: event.time_s,
  }));
  if (
    !events.every(
      (event) =>
        Number.isFinite(event.time_s) && Number.isSafeInteger(event.frame) && event.frame >= 0,
    )
  )
    return null;
  events.sort((a, b) => a.time_s - b.time_s);
  const byName = new Map(events.map((event) => [event.name, event]));
  const definitions: Partial<Record<Role, Document["terms"][string]>> = {};
  let sign = "";
  let limit = 0;
  for (const role of roles) {
    const key = role + "_" + id;
    const rows = doc.rows.filter((row) => row.term_id === key);
    if (!rows.length) continue;
    const term = doc.terms[key];
    if (term?.role !== role || term.unit !== "deg" || !term.frame || !term.sign_convention)
      return null;
    if (
      sign &&
      (term.sign_convention !== sign ||
        term.frame !== definitions.lead?.frame ||
        term.profile !== definitions.lead.profile)
    )
      return null;
    definitions[role] = term;
    sign = term.sign_convention;
    const side = (role === "lead") === (doc.handedness === "right") ? "L" : "R";
    for (const row of rows) {
      const slot = byName.get(row.event);
      if (
        !slot ||
        slot[role] ||
        slot.time_s !== row.time_s ||
        slot.frame !== row.frame ||
        row.role !== role ||
        row.side !== side ||
        !row.observability ||
        !Array.isArray(row.calibration)
      )
        return null;
      if (row.value_deg !== null) {
        if (!Number.isFinite(row.value_deg) || row.invalid_reason) return null;
        limit = Math.max(limit, Math.abs(row.value_deg));
      }
      slot[role] = row;
    }
  }
  if (!sign) return null;
  // Fit both roles once. Filtering hands or moving the pin must never change the scale.
  return { id, sign, definitions, events, limit: Math.max(5, Math.ceil(limit / 5) * 5) };
}

/** Derive paired terms from the registry metadata carried by the versioned export. */
export function wristEvents(doc: Document) {
  if (
    doc.schema !== EVENT_TABLE_SCHEMA_ID ||
    doc.schema_version !== 2 ||
    doc.units.angle !== "deg" ||
    doc.units.time !== "s" ||
    !doc.events ||
    !["left", "right"].includes(doc.handedness)
  )
    return [];
  const ids = new Set<string>();
  for (const key of Object.keys(doc.terms)) {
    const match = /^(?:lead|trail)_((?:wrist|forearm)_.+)$/.exec(key);
    if (match) ids.add(match[1]);
  }
  return Array.from(ids, (id) => family(doc, id)).filter(
    (v): v is NonNullable<typeof v> => v !== null,
  );
}

export type WristSeries = ReturnType<typeof wristEvents>[number];

export const presets = {
  isb: "ISB Wu 2005",
  wrist_imu_sidecar: "Wrist-IMU Sidecar",
  amm: "AMM 3D Golf",
} as const;
export type Convention = keyof typeof presets;

// Match the source registry in anatomical_angles/terms.py, including the
// ulnar-positive deviation exported in schema v2.
const axes = {
  wrist_flexion_extension: "flexion positive, extension negative",
  wrist_ulnar_deviation: "ulnar positive, radial negative",
  wrist_axial_rotation: "pronation sense positive (third wrist angle)",
  forearm_pronation: "pronation positive, supination negative",
} as const;

function axisOf(id: string) {
  if (!/^(lead|trail)_/.test(id)) return null;
  const name = id.replace(/^(lead|trail)_/, "");
  return Object.prototype.hasOwnProperty.call(axes, name) ? (name as keyof typeof axes) : null;
}

/** Refuse conversion of a partial or incompatible source definition. */
export function supportsPresets(doc: Document) {
  const valid = new Set(wristEvents(doc).map((series) => series.id));
  const ids = new Set(doc.rows.map((row) => row.term_id).filter(axisOf));
  return (
    ids.size > 0 &&
    [...ids].every((id) => {
      const axis = axisOf(id)!;
      const term = doc.terms[id];
      return (
        valid.has(axis) &&
        term.profile === (axis === "forearm_pronation" ? "isb_elbow" : "isb_wrist") &&
        typeof term.sign_convention === "string" &&
        term.sign_convention.split(";")[0] === axes[axis]
      );
    })
  );
}

function direction(axis: keyof typeof axes, sidecar: boolean): [number, string] {
  switch (axis) {
    case "wrist_flexion_extension":
      return [-1, sidecar ? "+ Extension (Cup) / − Flexion (Bow)" : "+ Extension / − Flexion"];
    case "wrist_ulnar_deviation":
      return sidecar ? [-1, "+ Radial (Cock) / − Ulnar (Uncock)"] : [1, "+ Ulnar / − Radial"];
    case "wrist_axial_rotation":
      return [1, "+ Pronation sense / − Supination sense (third wrist angle)"];
    case "forearm_pronation":
      return [1, sidecar ? "+ CCW (Pronation) / − CW (Supination)" : "+ Pronation / − Supination"];
  }
}

/** Always derive the displayed table and snapshots from the original measurements. */
export function displayWristEvents(
  doc: Document,
  convention: Convention,
  relative: boolean,
): Document {
  if (convention === "isb") return doc;
  const sidecar = convention === "wrist_imu_sidecar";
  const terms = { ...doc.terms };
  const offsets = new Map(
    doc.rows.filter((r) => r.event === "address").map((r) => [r.term_id, r.value_deg]),
  );
  const rows = doc.rows.map((row) => {
    const axis = axisOf(row.term_id);
    if (!axis) return row;
    const [sign, label] = direction(axis, sidecar);
    terms[row.term_id] = { ...terms[row.term_id], sign_convention: label };
    if (row.value_deg === null) return row;
    const offset = sidecar && relative ? offsets.get(row.term_id) : 0;
    if (offset == null) return { ...row, value_deg: null, invalid_reason: "Address unavailable" };
    const value = sign * (row.value_deg - offset);
    return Number.isFinite(value)
      ? { ...row, value_deg: value }
      : { ...row, value_deg: null, invalid_reason: "Invalid angle" };
  });
  return { ...doc, terms, rows };
}
