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
