import { useState } from "react";
import { Button } from "../../ui/Button";
import { Select } from "../../ui/Select";
import type { KinematicsDocument, Point } from "../kinematicsDocument";
import { frameMarker } from "./framing";
import { applyView, type ReplayOrbit } from "./viewpoint";

export interface Framing {
  data: KinematicsDocument;
  place: (point: Point) => Point;
  frame: number;
  start: number;
  end: number;
  centered: boolean;
  setCentered: (on: boolean) => void;
}

interface Props extends Framing {
  orbit: ReplayOrbit;
  announce: (message: string) => void;
}

export function FrameMarker({
  data,
  frame,
  start,
  end,
  place,
  setCentered,
  orbit,
  announce,
}: Props) {
  const [source, setSource] = useState(data);
  const [open, setOpen] = useState(false);
  const [marker, select] = useState(0);
  if (source !== data) {
    setSource(data);
    setOpen(false);
    select(0);
  }

  function frameView(mode: "center" | "range") {
    const range = mode === "range";
    const span = range ? { start, end } : { start: frame, end: frame };
    try {
      const saved = frameMarker(orbit, { frames: data.frames, place, marker, ...span }, mode);
      applyView(orbit, saved);
      setCentered(true);
      const label = range ? `Frames ${start + 1}–${end + 1}` : `Frame ${frame + 1}`;
      announce(`${data.joints[marker].name} · ${label} · Fixed camera`);
    } catch {
      announce("Cannot frame this marker. Widen the view or shorten the interval.");
    }
  }

  return (
    <div className="space-y-2">
      <Button variant="secondary" aria-expanded={open} onClick={() => setOpen(!open)}>
        Frame Marker
      </Button>
      {open && (
        <>
          <div className="flex flex-wrap items-end gap-2">
            <label className="flex min-w-0 flex-auto flex-col gap-1">
              Camera Marker
              <Select
                aria-label="Camera Marker"
                value={marker}
                onChange={(event) => select(Number(event.target.value))}
              >
                {data.joints.map(({ name }, i) => (
                  <option key={name} value={i}>
                    {name}
                  </option>
                ))}
              </Select>
            </label>
            <Button variant="secondary" onClick={() => frameView("center")}>
              Center Here
            </Button>
            <Button variant="secondary" onClick={() => frameView("range")}>
              Fit Marker Path
            </Button>
          </div>
          <p className="text-xs">
            Center on the recorded frame or fit the marker across the review interval. The camera
            stays fixed during playback.
          </p>
        </>
      )}
    </div>
  );
}
