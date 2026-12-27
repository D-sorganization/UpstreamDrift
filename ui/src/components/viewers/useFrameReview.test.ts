import { act, renderHook } from "@testing-library/react";
import { expect, it } from "vitest";
import type { KinematicsDocument } from "./kinematicsDocument";
import { useFrameReview } from "./useFrameReview";

const clip: KinematicsDocument = {
  schema_version: "kinematics-3d/1",
  up_axis: "z",
  frame_rate_hz: 120,
  joints: [{ name: "Wrist", parent: null }],
  frames: Array.from({ length: 8 }, (_, i) => [[i, 0, 0]]),
};

it("expands just the required edge to reach a recorded frame outside the loop", () => {
  const { result } = renderHook(() => useFrameReview(clip, false));
  act(() => result.current.seek(3, { start: 2, end: 5 }));
  act(() => result.current.press());
  act(() => result.current.setView({ data: clip, frame: 1 }));
  expect(result.current).toMatchObject({ start: 1, end: 5, frame: 1, playing: false });
  act(() => result.current.setView({ data: clip, frame: 7 }));
  expect(result.current).toMatchObject({ start: 1, end: 7, frame: 7 });
});

it("ignores invalid sample numbers or a request for a different document", () => {
  const { result } = renderHook(() => useFrameReview(clip, true));
  for (const frame of [-1, 1.5, 8, NaN]) {
    act(() => result.current.setView({ data: clip, frame }));
  }
  act(() => result.current.setView({ data: { ...clip }, frame: 2 }));
  expect(result.current.frame).toBe(0);
});
