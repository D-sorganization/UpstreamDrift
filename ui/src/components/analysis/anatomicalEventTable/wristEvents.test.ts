import { expect, it } from "vitest";
import golden from "./fixtures/eventTableView.json";
import type { AnatomicalEventTableDocument } from "./eventTableView";
import { wristEvents } from "./wristEvents";

const source = golden.document as AnatomicalEventTableDocument;

it("groups by the registry term, orders by time and uses both sides for the scale", () => {
  const trials = wristEvents({ ...source, rows: [...source.rows].reverse() });
  expect(trials).toHaveLength(4);
  const flexion = trials.find((item) => item.id === "wrist_flexion_extension")!;
  expect(flexion.events.map((e) => e.name)).toEqual(["top", "impact"]);
  expect(flexion.limit).toBe(20);
  expect(flexion.events[0].lead).toBe(source.rows[0]);
  expect(flexion.events[0].trail).toBe(source.rows[4]);
  expect(flexion.sign).toContain("flexion positive");
});

it("uses the export's actual side for a left-handed player", () => {
  const rows = source.rows.map((row) => ({ ...row, side: row.side === "R" ? "L" : "R" }));
  const left = wristEvents({ ...source, rows, handedness: "left" });
  expect(left[0].events[0].lead?.side).toBe("R");
  expect(left[0].events[0].trail?.side).toBe("L");
});

it("preserves an explicit missing value and distinguishes an absent term", () => {
  const rows = source.rows.filter((row) => row !== source.rows[1]);
  const ulnar = wristEvents({ ...source, rows }).find((t) => t.id === "wrist_ulnar_deviation")!;
  expect(ulnar.events[0].lead).toBeUndefined();
  expect(ulnar.events[1].trail).toMatchObject({
    value_deg: null,
    invalid_reason: "marker occluded",
  });
});

it.each(["side", "frame", "unit", "event", "duplicate", "sign", "time", "role"])(
  "withholds a conflicting %s while keeping other families available",
  (conflict) => {
    const doc = structuredClone(source);
    const row = doc.rows[0];
    if (conflict === "side") row.side = "R";
    if (conflict === "frame") row.frame += 1;
    if (conflict === "unit") doc.terms[row.term_id].unit = "rad";
    if (conflict === "event") row.event = "unknown";
    if (conflict === "duplicate") doc.rows.push(row);
    if (conflict === "sign") doc.terms[row.term_id].sign_convention = "other";
    if (conflict === "time") row.time_s += 1;
    if (conflict === "role") row.role = "trail";
    const ids = wristEvents(doc).map((t) => t.id);
    expect(ids).not.toContain("wrist_flexion_extension");
    expect(ids).toHaveLength(3);
  },
);

it("withholds unsupported versions, missing clocks and incompatible units", () => {
  expect(wristEvents({ ...source, schema_version: 1 })).toEqual([]);
  expect(wristEvents({ ...source, events: {} })).toEqual([]);
  expect(wristEvents({ ...source, units: { time: "ms", angle: "deg" } })).toEqual([]);
});
