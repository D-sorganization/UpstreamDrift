import { describe, expect, it } from "vitest";
import {
  createLessonFocus,
  focusNeighborNames,
  type LessonFocusState,
  ribbonHistory,
  setFocusMarker,
  switchAttention,
  toggleExtraLink,
  toggleGrid,
} from "./lessonFocus";

const MARKERS = ["Hip", "Head", "Hand"];
const JOINTS = [
  { name: "Hip", parent: null },
  { name: "Head", parent: "Hip" },
  { name: "Hand", parent: "Head" },
];
const FRAMES = [
  [[0, 0, 0], [0, 1, 0], [1, 1, 0]],
  [[0, 0, 0], [0, 2, 0], [2, 2, 0]],
  [[0, 0, 0], [0, 3, 0], [3, 3, 0]],
] as const;
describe("createLessonFocus", () => {
  it("starts on the first two markers with the grid visible", () => {
    expect(createLessonFocus(MARKERS)).toEqual({
      markers: MARKERS,
      startMarker: "Hip",
      endMarker: "Head",
      active: "start",
      showGrid: true,
      extraLinks: [],
    });
  });

  it("rejects wrong types, booleans, duplicates and too few markers", () => {
    expect(() => createLessonFocus("Hip" as never)).toThrow(TypeError);
    expect(() => createLessonFocus([true] as never)).toThrow(TypeError);
    expect(() => createLessonFocus(["Hip"])).toThrow(RangeError);
    expect(() => createLessonFocus(["Hip", "Hip"])).toThrow(RangeError);
    expect(() => createLessonFocus(["Hip", " "])).toThrow(RangeError);
  });

  it("keeps space-padded names raw, as the document parser does", () => {
    expect(createLessonFocus(["LASI ", " RASI"])).toMatchObject({
      markers: ["LASI ", " RASI"],
      startMarker: "LASI ",
      endMarker: " RASI",
    });
    expect(createLessonFocus(["Hip", "Hip "])).toMatchObject({
      startMarker: "Hip",
      endMarker: "Hip ",
    });
    const state = createLessonFocus(["Hip", "Head", "Hand "]);
    expect(setFocusMarker(state, "start", "Hand ").startMarker).toBe("Hand ");
    expect(setFocusMarker(state, "end", "Hand ").endMarker).toBe("Hand ");
    expect(() => setFocusMarker(state, "end", "Hand")).toThrow(RangeError);
    expect(() => createLessonFocus(["Hip ", "Hip "])).toThrow(RangeError);
  });
});
describe("attention, grid and links", () => {
  it("switches attention between endpoints without changing the selection", () => {
    const state = setFocusMarker(createLessonFocus(MARKERS), "end", "Hand");
    expect(switchAttention(state)).toMatchObject({ active: "end", endMarker: "Hand" });
    expect(switchAttention(switchAttention(state))).toMatchObject({ active: "start" });
  });

  it("keeps endpoints distinct by swapping when a marker is reused", () => {
    const state = createLessonFocus(MARKERS);
    expect(setFocusMarker(state, "end", "Hip")).toMatchObject({
      startMarker: "Head",
      endMarker: "Hip",
    });
    expect(() => setFocusMarker(state, "middle" as never, "Hand")).toThrow(TypeError);
    expect(() => setFocusMarker(state, "end", true as never)).toThrow(TypeError);
    expect(() => setFocusMarker(state, "end", "Foot")).toThrow(RangeError);
  });

  it("toggles the grid and editable links symmetrically", () => {
    const state = createLessonFocus(MARKERS);
    expect(toggleGrid(state).showGrid).toBe(false);
    expect(toggleGrid(toggleGrid(state)).showGrid).toBe(true);
    const linked = toggleExtraLink(state, "Hip", "Hand");
    expect(linked.extraLinks).toEqual([["Hand", "Hip"]]);
    expect(toggleExtraLink(linked, "Hand", "Hip").extraLinks).toEqual([]);
    expect(() => toggleExtraLink(state, "Hip", "Hip")).toThrow(RangeError);
    expect(() => toggleExtraLink(state, "Hip", "Foot")).toThrow(RangeError);
    expect(() => toggleGrid({ ...state, showGrid: Number.NaN } as never)).toThrow(TypeError);
  });

  it("reports parent, children and linked neighbours of the active marker at once", () => {
    const linked = toggleExtraLink(createLessonFocus(MARKERS), "Head", "Hand");
    expect(focusNeighborNames(linked, JOINTS)).toEqual(["Head"]); // Active: Hip.
    const focused = switchAttention(linked); // Active: Head (parent, child, link).
    expect(focusNeighborNames(focused, JOINTS)).toEqual(["Hand", "Hip"]);
    const single: LessonFocusState = { ...createLessonFocus(MARKERS), markers: ["Hip"], startMarker: "Hip", endMarker: "Hip", extraLinks: [] };
    expect(focusNeighborNames(single, JOINTS)).toEqual(["Head"]);
  });
});
describe("ribbonHistory", () => {
  it("returns recorded consecutive samples from the loop start, capped", () => {
    expect(ribbonHistory(FRAMES, 2, 2, 1)).toEqual([
      [2, 2, 0],
      [3, 3, 0],
    ]);
    const long = Array.from({ length: 600 }, (_, i) => [[i, 0, 0]]);
    expect(ribbonHistory(long, 0, 599, 0)).toHaveLength(512);
    expect(ribbonHistory(long, 0, 599, 0)[0]).toEqual([88, 0, 0]);
  });

  it("validates indices, coordinates and the cap (DbC)", () => {
    expect(() => ribbonHistory(FRAMES, true as never, 1, 0)).toThrow(TypeError);
    expect(() => ribbonHistory(FRAMES, Number.NaN, 1, 0)).toThrow(RangeError);
    expect(() => ribbonHistory(FRAMES, 9, 1, 0)).toThrow(RangeError);
    expect(() => ribbonHistory(FRAMES, 0, 1.5, 0)).toThrow(RangeError);
    expect(() => ribbonHistory(FRAMES, 0, 2, 3)).toThrow(RangeError);
    expect(() =>
      ribbonHistory([[[0, Number.POSITIVE_INFINITY, 0]]], 0, 0, 0),
    ).toThrow(RangeError);
    expect(() => ribbonHistory(FRAMES, 0, 1, 0, 0)).toThrow(RangeError);
  });
});
