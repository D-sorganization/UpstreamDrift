/**
 * Shared viewer for any tool result whose contract names `kinematics_3d`
 * (#17292): a split pane on wide screens, Scene and Data tabs on phones.
 */

import { lazy, memo, Suspense, useId, useMemo, useState } from "react";
import { useSyncExternalStore, type ReactNode } from "react";
import { useFrameReview } from "./useFrameReview";
import { scenePoints } from "./playback";
import { Button } from "../ui/Button";
import { Select } from "../ui/Select";
import { ErrorBoundary } from "../ui/ErrorBoundary";
import type { KinematicsDocument } from "./kinematicsDocument";
import { fitToScene, parseKinematicsDocument } from "./kinematicsDocument";
import { buildSwingRibbon, type SwingRibbon } from "./swingRibbon";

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

type View = { data: KinematicsDocument; frame: number };

function Scene({ data, frame, position, ribbon }: View & { position: number; ribbon: SwingRibbon | null }) {
  const points = scenePoints(data.frames, position);
  const place = useMemo(() => fitToScene(data), [data]);
  const joints = data.joints.map((joint, index) => ({
    ...joint,
    position: place(points[index]),
    confidence: 1,
  }));
  // Same fit (floor/scale) as the skeleton; geometry only changes with the
  // ribbon, so seeking never remounts the Canvas.
  const ribbonGeometry = useMemo(() => ribbon && ({
    pathA: ribbon.samples.map((sample) => place(sample.a)),
    pathB: ribbon.samples.map((sample) => place(sample.b)),
    triangles: ribbon.triangles.map((point) => place(point)),
  }), [ribbon, place]);
  return (
    <div
      role="img"
      aria-label={position === frame
        ? `3D Skeleton: Frame ${frame + 1} of ${data.frames.length}`
        : `3D Skeleton: Between Frames ${frame + 1} and ${frame + 2}`}
      className="relative h-80 overflow-hidden rounded [&>div]:h-[150%] md:col-span-2 md:h-96"
    >
      {/* The scene's camera looks at the floor: crop the empty part below it. */}
      <ErrorBoundary fallback="3D View Unavailable">
        <Suspense fallback="Loading 3D View…">
          <MocapSkeleton3D joints={joints} ribbon={ribbonGeometry} />
        </Suspense>
      </ErrorBoundary>
      <span className="pointer-events-none absolute top-3 left-3 rounded bg-black/85 px-2 py-1 text-xs font-medium text-white">
        {position === frame ? "Recorded" : "Interpolated"} · <span>{data.frame_rate_hz} Hz</span>
      </span>
    </div>
  );
}

const Joints = memo(function Joints({ data, frame }: View) {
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
}, (a, b) => a.data === b.data && a.frame === b.frame);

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

function ReviewControls({ review, reduced, rate }: {
  rate: number;
  review: ReturnType<typeof useFrameReview>;
  reduced: boolean;
}) {
  const { start, end, frame, last, step, seek, adjust, speed, repeat, smooth } = review;
  const durationMs = (end - start) * 1000 / rate;
  return (
    <div className="mt-2 space-y-2 border-t border-token-border pt-3">
      <div className="flex flex-wrap items-center gap-2">
        <Button variant="secondary" onClick={() => step(-1)}>
          Previous Frame
        </Button>
        {!reduced && <>
          <Button variant="secondary" onClick={() => step(1)}>
            Next Frame
          </Button>
          <label className="flex items-center gap-2">
            Speed
            <Select value={speed}
              onChange={(event) => adjust({ speed: Number(event.target.value) })}>
              {[0.1, 0.25, 0.5, 1].map((value) =>
                <option key={value} value={value}>{value}×</option>)}
            </Select>
          </label>
          <label className="flex min-h-11 items-center gap-2 px-1">
            <input type="checkbox" checked={repeat} onChange={() => adjust({ repeat: !repeat })} />
            Repeat
          </label>
          <label className="flex min-h-11 items-center gap-2 px-1">
            <input type="checkbox" checked={smooth} onChange={() => adjust({ smooth: !smooth })} />
            Smooth Motion
          </label>
        </>}
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <span className="mr-2 font-semibold tabular-nums">
          Frames {start + 1}–{end + 1} · <span>{Number(durationMs.toFixed(2))} ms</span>
        </span>
        <Button variant="secondary" disabled={frame === end}
          onClick={() => seek(frame, { start: frame, end })}>Set Start</Button>
        <Button variant="secondary" disabled={frame === start}
          onClick={() => seek(frame, { start, end: frame })}>Set End</Button>
        <Button variant="secondary" disabled={!start && end === last}
          onClick={() => seek(frame, { start: 0, end: last })}>Reset Range</Button>
      </div>
      {smooth && !reduced && <p className="text-xs">
        Interpolated Scene · Smooth Motion applies to the 3D orbit view during playback. The table follows the preceding recorded
        frame. Pause to inspect the recorded pose.
      </p>}
    </div>
  );
}

const RIBBON_WINDOWS = [10, 30, 60, 120];

/** Optional two-marker ribbon controls (#17749); off by default. */
function RibbonControls({ data, settings, onChange }: {
  data: KinematicsDocument;
  settings: { enabled: boolean; markerA: string; markerB: string; windowFrames: number };
  onChange: (next: typeof settings) => void;
}) {
  const names = data.joints.map((joint) => joint.name);
  const swapIfClash = (patch: Partial<typeof settings>) => {
    const next = { ...settings, ...patch };
    if (next.markerA === next.markerB)
      [next.markerA, next.markerB] = [next.markerB, next.markerA];
    onChange(next);
  };
  const select = (label: string, value: string, apply: (v: string) => void) => (
    <label className="flex items-center gap-2">
      {label}
      <Select value={value} onChange={(event) => apply(event.target.value)}>
        {names.map((name) => <option key={name} value={name}>{name}</option>)}
      </Select>
    </label>
  );
  return (
    <div className="mt-2 flex flex-wrap items-center gap-3 border-t border-token-border pt-3">
      <label className="flex min-h-11 items-center gap-2 px-1">
        <input type="checkbox" checked={settings.enabled}
          onChange={() => onChange({ ...settings, enabled: !settings.enabled })} />
        Show Swing Ribbon
      </label>
      {settings.enabled && <>
        {select("Marker A", settings.markerA, (markerA) => swapIfClash({ markerA }))}
        {select("Marker B", settings.markerB, (markerB) => swapIfClash({ markerB }))}
        <label className="flex items-center gap-2">
          History Window
          <Select value={settings.windowFrames}
            onChange={(event) => onChange({ ...settings, windowFrames: Number(event.target.value) })}>
            {RIBBON_WINDOWS.map((windowFrames) =>
              <option key={windowFrames} value={windowFrames}>{windowFrames} frames</option>)}
          </Select>
        </label>
      </>}
    </div>
  );
}

function Motion({ data }: { data: KinematicsDocument }) {
  const phone = useSyncExternalStore(...PHONE);
  const reduced = useSyncExternalStore(...REDUCED_MOTION);
  const review = useFrameReview(data, reduced);
  const { frame, position, last, playing, press, setView, start, end } = review;
  const [ribbonSettings, setRibbonSettings] = useState(() => ({
    data, enabled: false,
    markerA: data.joints[0]?.name ?? "", markerB: data.joints[1]?.name ?? "",
    windowFrames: 30,
  }));
  if (ribbonSettings.data !== data)
    setRibbonSettings({ data, enabled: false, markerA: data.joints[0]?.name ?? "", markerB: data.joints[1]?.name ?? "", windowFrames: 30 });
  const ribbon = useMemo(() => {
    if (!ribbonSettings.enabled || data.joints.length < 2) return null;
    try {
      return buildSwingRibbon({
        frames: data.frames, joints: data.joints,
        markerA: ribbonSettings.markerA, markerB: ribbonSettings.markerB,
        start, end, frame, windowFrames: ribbonSettings.windowFrames,
      });
    } catch { return null; }
  }, [ribbonSettings, data, start, end, frame]);
  const view = { data, frame, position, ribbon };
  const rate = data.frame_rate_hz;
  const time = (frame / rate).toFixed(3);
  const status = `Frame ${frame + 1} of ${last + 1}, ${time} s`;
  const panels = [<Scene key={0} {...view} />, <Joints key={1} {...view} />];
  return (
    <section aria-label="3D Kinematics" className={BOX}>
      {phone ? (
        <PhoneTabs panels={panels} />
      ) : (
        <div className="grid grid-cols-3 gap-4">{panels}</div>
      )}
      <div className="mt-3 flex items-center gap-3">
        <Button
          onClick={press}
          disabled={!last}
          className="min-w-20"
        >
          {reduced ? "Next Frame" : playing ? "Pause" : "Play"}
        </Button>
        <input
          type="range"
          aria-label="Frame"
          aria-valuetext={status}
          min={start}
          max={end}
          value={frame}
          onChange={(event) => setView({ data, frame: +event.target.value })}
          className="sidekick-focus-ring min-h-11 min-w-0 flex-1 accent-(--sidekick-color-focus)"
        />
        <p className="w-28 text-right tabular-nums">{status}</p>
      </div>
      {data.joints.length >= 2 && <RibbonControls data={data} settings={ribbonSettings}
        onChange={(patch) => setRibbonSettings({ ...ribbonSettings, ...patch })} />}
      {ribbon && <p className="mt-2 text-xs tabular-nums" children={
        `Ribbon samples frames ${ribbon.firstFrame + 1}–${ribbon.lastFrame + 1} (${ribbon.frameCount} recorded) · ${ribbon.markerA}–${ribbon.markerB}. Solid lines are the recorded paths; the translucent surface between them is illustrative.`
      } />}
      {last > 0 && <ReviewControls rate={data.frame_rate_hz} review={review} reduced={reduced} />}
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
