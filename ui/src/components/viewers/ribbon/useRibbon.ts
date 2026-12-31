import { useMemo, useState } from "react";
import type { KinematicsDocument } from "../kinematicsDocument";
import { sweepRange } from "./range";

const initial = { a: 0, b: 1, history: 250, grid: false, every: 0, fill: true, open: false };
type Options = typeof initial;

/** A selection belongs to one parsed document, including when joint names are reused. */
export function useRibbon(data: KinematicsDocument, start: number, frame: number) {
  const [saved, save] = useState({ data, options: initial });
  const options = saved.data === data ? saved.options : initial;
  if (saved.data !== data) save({ data, options: initial });
  const { a, b, history, grid, every, fill, open } = options;
  const ribbon = useMemo(
    () =>
      open
        ? {
            a,
            b,
            fill,
            grid,
            every,
            range: sweepRange(data.frame_rate_hz, start, frame, history),
          }
        : undefined,
    [open, a, b, fill, grid, every, data, start, frame, history],
  );

  function update(patch: Partial<Options>) {
    save({ data, options: { ...options, ...patch } });
  }
  return { data, ribbon, options, update };
}
