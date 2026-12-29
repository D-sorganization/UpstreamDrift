import { memo, useLayoutEffect, useRef, useState } from "react";
import { Button } from "../../ui/Button";
import { applyView, snapshot, type ReplayOrbit, type SavedView } from "./viewpoint";
import { FrameMarker, type Framing } from "./FrameMarker";

type Slot = "A" | "B";
type Views = Partial<Record<Slot, SavedView & { centered: boolean }>>;
type Props = { orbit: ReplayOrbit; clip: object; framing?: Framing };

/** Outlives the scene, which remounts when a phone turns or the Data tab opens. */
const SAVED = new WeakMap<object, Views>();

export const CameraPanel = memo(function CameraPanel({ orbit, clip, framing }: Props) {
  const previous = useRef(clip);
  const [views, setViews] = useState<Views>(() => SAVED.get(clip) ?? {});
  const [message, announce] = useState("");
  const [source, setSource] = useState(clip);
  if (source !== clip) {
    setSource(clip);
    setViews(SAVED.get(clip) ?? {});
    announce("");
  }

  useLayoutEffect(() => {
    if (previous.current !== clip) applyView(orbit, null);
    previous.current = clip;
  }, [clip, orbit]);

  function save(slot: Slot) {
    try {
      const next = { ...views, [slot]: { ...snapshot(orbit), centered: framing?.centered ?? false } };
      SAVED.set(clip, next);
      setViews(next);
      announce("Saved camera " + slot);
    } catch {
      announce("Unable to save the current camera");
    }
  }

  function recall(slot?: Slot) {
    const view = slot ? views[slot] : null;
    if (view === undefined) return;
    applyView(orbit, view);
    framing?.setCentered(view?.centered ?? false);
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
      {framing && <FrameMarker {...framing} orbit={orbit} announce={announce} />}
      <p className="text-xs" role="status">{message || "Orbit, pan or zoom, then save a view."}</p>
    </div>
  );
});
