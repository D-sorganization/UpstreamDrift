/**
 * Shared viewer for any tool result whose contract names `kinematics_3d`
 * (#17292): a split pane on wide screens, Scene and Data tabs on phones.
 */

import { lazy, Suspense, useEffect, useId, useMemo, useState } from "react";
import { useSyncExternalStore, type ReactNode } from "react";
import { ErrorBoundary } from "../ui/ErrorBoundary";
import { PosePane } from "./PosePane";
import { DEFAULT_POSE } from "./poseTrail";
import type { KinematicsDocument } from "./kinematicsDocument";
import { fitToScene, parseKinematicsDocument } from "./kinematicsDocument";

// Lazy so that three.js stays out of the initial chunk.
const MocapSkeleton3D = lazy(() => import("../visualization/MocapSkeleton3D"));

const SURFACE =
  "border-(--sidekick-color-border) bg-(--sidekick-color-surface) text-(--sidekick-color-text)";
const BOX = `rounded border p-3 text-sm wrap-anywhere ${SURFACE}`;
const BUTTON =
  "sidekick-focus-ring min-h-11 justify-center font-semibold border-(--sidekick-color-border)";

/** The two `useSyncExternalStore` arguments that follow one media query. */
function watchMedia(query: string) {
  const subscribe = (onChange: () => void) => {
    const media = window.matchMedia(query);
    media.addEventListener("change", onChange);
    return () => media.removeEventListener("change", onChange);
  };
  return [subscribe, () => window.matchMedia(query).matches] as const;
}
const PHONE = watchMedia("(max-width: 767px)");
const REDUCED_MOTION = watchMedia("(prefers-reduced-motion: reduce)");

/** `playFrom` is the frame that playback started from; absent while paused. */
type View = { data: KinematicsDocument; frame: number; playFrom?: number };

function Scene({ data, frame }: View) {
  const place = useMemo(() => fitToScene(data), [data]);
  const joints = data.joints.map((joint, index) => ({
    ...joint,
    position: place(data.frames[frame][index]),
    confidence: 1,
  }));
  return (
    <div
      role="img"
      aria-label={`3D Skeleton: Frame ${frame + 1} of ${data.frames.length}`}
      className="h-80 overflow-hidden rounded *:h-[150%] md:col-span-2 md:h-96"
    >
      {/* The scene's camera looks at the floor: crop the empty part below it. */}
      <ErrorBoundary fallback="3D View Unavailable">
        <Suspense fallback="Loading 3D View…">
          <MocapSkeleton3D joints={joints} />
        </Suspense>
      </ErrorBoundary>
    </div>
  );
}

function Joints({ data, frame }: View) {
  return (
    <div
      role="region"
      aria-label="Joint Position Table"
      tabIndex={0}
      className="sidekick-focus-ring h-80 overflow-auto tabular-nums md:h-96 [&_td]:p-1 [&_td]:whitespace-nowrap [&_th]:p-1 [&_th:first-child]:text-left [&_tr]:border-b [&_tr]:border-(--sidekick-color-border)"
    >
      <table aria-label="Joint Positions" className="w-full text-right">
        <thead className={`sticky top-0 ${SURFACE}`}>
          <tr>
            {["Joint", "X (m)", "Y (m)", "Z (m)"].map((heading) => (
              <th key={heading} scope="col" children={heading} />
            ))}
          </tr>
        </thead>
        <tbody>
          {data.joints.map(({ name }, index) => (
            <tr key={name}>
              <th scope="row" className="font-normal" children={name} />
              {data.frames[frame][index].map((value, axis) => (
                <td key={axis}>{value.toFixed(3)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function PhoneTabs({ panels }: { panels: ReactNode[] }) {
  const [active, setActive] = useState(0);
  const id = useId();
  return (
    <>
      <div
        role="tablist"
        aria-label="Kinematics Views"
        className="mb-3 flex"
        onKeyDown={({ key, currentTarget }) => {
          if (key !== "ArrowLeft" && key !== "ArrowRight") return;
          const next = 1 - active; // Two tabs: either arrow reaches the other.
          setActive(next);
          currentTarget.querySelectorAll("button")[next].focus();
        }}
      >
        {["Scene", "Data"].map((tab, index) => (
          <button
            key={tab}
            type="button"
            role="tab"
            id={id + index}
            aria-controls={id}
            aria-selected={index === active}
            tabIndex={index === active ? 0 : -1}
            onClick={() => setActive(index)}
            className={`${BUTTON} flex-1 border-b-2 aria-selected:border-current`}
            children={tab}
          />
        ))}
      </div>
      <div role="tabpanel" id={id} aria-labelledby={id + active}>
        {panels[active]}
      </div>
    </>
  );
}

function Motion({ data }: { data: KinematicsDocument }) {
  const [pose, setPose] = useState({ data, settings: DEFAULT_POSE });
  if (pose.data !== data) setPose({ data, settings: DEFAULT_POSE });
  const phone = useSyncExternalStore(...PHONE);
  const reduced = useSyncExternalStore(...REDUCED_MOTION);
  const [view, setView] = useState<View>({ data, frame: 0 });
  if (view.data !== data) setView({ data, frame: 0 }); // Rewind a new clip.
  const { frame, playFrom } = view;
  const rate = data.frame_rate_hz;
  const last = data.frames.length - 1;
  const playing = playFrom !== undefined && !reduced;
  useEffect(() => {
    if (!playing) return;
    // Follow the clock, so a slow display drops frames instead of slowing down.
    const start = performance.now();
    let request = requestAnimationFrame(function tick() {
      const elapsed = ((performance.now() - start) * rate) / 1000;
      const next = Math.min(last, playFrom + Math.floor(elapsed));
      if (next === last) return setView({ data, frame: last });
      setView((old) => (old.frame === next ? old : { ...old, frame: next }));
      request = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(request);
  }, [data, playing, playFrom, rate, last]);

  const press = () => {
    if (playing) return setView({ data, frame });
    const start = frame === last ? 0 : frame; // Replay a finished clip.
    if (!reduced) return setView({ data, frame: start, playFrom: start });
    setView({ data, frame: frame === last ? 0 : frame + 1 });
  };
  const time = (frame / rate).toFixed(3);
  const status = `Frame ${frame + 1} of ${last + 1}, ${time} s`;
  const panels = [
    <PosePane
      key={0}
      data={view.data}
      frame={frame}
      settings={pose.settings}
      change={(settings) => setPose({ data, settings })}
      seek={(index) => setView({ data, frame: index })}
    >
      <Scene {...view} />
    </PosePane>,
    <Joints key={1} {...view} />,
  ];
  return (
    <section aria-label="3D Kinematics" className={BOX}>
      {phone ? (
        <PhoneTabs panels={panels} />
      ) : (
        <div className="grid grid-cols-3 gap-4">{panels}</div>
      )}
      <div className="mt-3 flex items-center gap-3">
        <button
          type="button"
          onClick={press}
          className={`${BUTTON} min-w-20 rounded border px-3`}
        >
          {reduced ? "Next Frame" : playing ? "Pause" : "Play"}
        </button>
        <input
          type="range"
          aria-label="Frame"
          aria-valuetext={status}
          max={last}
          value={frame}
          onChange={(event) => setView({ data, frame: +event.target.value })}
          className="sidekick-focus-ring min-h-11 min-w-0 flex-1"
        />
        <p className="w-28 text-right tabular-nums">{status}</p>
      </div>
    </section>
  );
}

/** `document` is the untrusted result body; it is validated before drawing. */
export function KinematicsViewer({ document }: { document: unknown }) {
  const data = useMemo(() => {
    try {
      return parseKinematicsDocument(document);
    } catch (error) {
      return `Invalid Kinematics Data: ${(error as Error).message}`;
    }
  }, [document]);
  if (typeof data === "string")
    return <p children={data} role="alert" className={BOX} />;
  if (data.frames.length === 0 || data.joints.length === 0)
    return <p children="No Motion to Display" role="status" className={BOX} />;
  return <Motion data={data} />;
}
