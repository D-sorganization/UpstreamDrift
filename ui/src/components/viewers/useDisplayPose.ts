import { useMemo } from "react";
import type { KinematicsDocument, Point } from "./kinematicsDocument";
import { scenePoints } from "./playback";
import { prepareArcs } from "./segmentArc";

/** What both drawings show at one clock position. `method` follows the frame rate badge. */
export type DisplayPose = { points: Point[]; status: "Recorded" | "Interpolated"; method: string };

export function linearPose(data: KinematicsDocument, position: number): DisplayPose {
  return {
    points: scenePoints(data.frames, position),
    status: Number.isInteger(position) ? "Recorded" : "Interpolated",
    method: "",
  };
}

/** One drawing per clock tick. Neither view can change what the other samples. */
export function useDisplayPose(data: KinematicsDocument, position: number, arcs: boolean) {
  const sample = useMemo(() => arcs ? prepareArcs(data) : null, [data, arcs]);
  return useMemo((): DisplayPose => {
    if (!sample || Number.isInteger(position)) return linearPose(data, position);
    const { points, fallback } = sample(position);
    const method = fallback
      ? ` · Linear Fallback on ${fallback} ${fallback === 1 ? "Link" : "Links"}`
      : " · Segment Arcs";
    return { points, status: "Interpolated", method };
  }, [data, position, sample]);
}
