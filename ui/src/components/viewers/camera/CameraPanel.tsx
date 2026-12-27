import { memo, useLayoutEffect, useRef, useState } from "react";
import { Button } from "../../ui/Button";
import { applyView, snapshot, type ReplayOrbit, type SavedView } from "./viewpoint";

type Slot = "A" | "B";
type Props = { orbit: ReplayOrbit; clip: object };

export const CameraPanel = memo(function CameraPanel({ orbit, clip }: Props) {
  const previous = useRef(clip);
  const [views, setViews] = useState<Partial<Record<Slot, SavedView>>>({});
  const [message, announce] = useState("");
  const [source, setSource] = useState(clip);
  if (source !== clip) {
    setSource(clip);
    setViews({});
    announce("");
  }

  useLayoutEffect(() => {
    if (previous.current !== clip) applyView(orbit, null);
    previous.current = clip;
  }, [clip, orbit]);

  function save(slot: Slot) {
    try {
      setViews({ ...views, [slot]: snapshot(orbit) });
      announce("Saved camera " + slot);
    } catch {
      announce("Unable to save the current camera");
    }
  }

  function recall(slot?: Slot) {
    const view = slot ? views[slot] : null;
    if (view === undefined) return;
    applyView(orbit, view);
    announce(slot ? "Restored camera " + slot : "Restored initial camera");
  }

  return (
    <div role="group" aria-label="Camera Views" className="mt-2 space-y-1">
      <div className="flex flex-wrap items-center gap-2">
        {(["A", "B"] as const).map((slot) => (
          <div key={slot} className="flex flex-wrap gap-1">
            <Button variant="secondary" onClick={() => save(slot)}>Save {slot}</Button>
            <Button variant="secondary" disabled={!views[slot]} onClick={() => recall(slot)}>
              Recall {slot}
            </Button>
          </div>
        ))}
        <Button variant="secondary" onClick={() => recall()}>Reset Camera</Button>
      </div>
      <p className="text-xs" role="status">{message || "Orbit, pan or zoom, then save a view."}</p>
    </div>
  );
});
