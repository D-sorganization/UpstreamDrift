import { useMemo } from "react";
import type { KinematicsDocument, Point } from "./kinematicsDocument";
import { scenePoints } from "./playback";
import { prepareArcs } from "./segmentArc";

export type DisplayPose = { points: Point[]; status: string };

export function linearPose(data: KinematicsDocument, position: number): DisplayPose {
  return {
    points: scenePoints(data.frames, position),
    status: Number.isInteger(position) ? "Recorded" : "Interpolated",
  };
}

/** One drawing per clock tick. Neither view can change what the other samples. */
export function useDisplayPose(data: KinematicsDocument, position: number, arcs: boolean) {
  const sample = useMemo(() => arcs ? prepareArcs(data) : null, [data, arcs]);
  return useMemo((): DisplayPose => {
    if (!sample || Number.isInteger(position)) return linearPose(data, position);
    const { points, fallback } = sample(position);
    const mode = fallback
      ? "Linear fallback on " + fallback + (fallback === 1 ? " link" : " links")
      : "Segment arcs";
    return { points, status: "Interpolated · " + mode };
  }, [data, position, sample]);
}
