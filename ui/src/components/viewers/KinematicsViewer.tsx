/**
 * Shared viewer for any tool result whose contract names `kinematics_3d`
 * (#17292): a split pane on wide screens, keyboard-accessible tabs on phones.
 */

import { lazy, memo, Suspense, useId, useMemo, useState } from "react";
import { useSyncExternalStore, type ReactNode } from "react";
import { TimeRuler } from "./timeRuler/TimeRuler";
import { MarkerLinks } from "./markerLinks/MarkerLinks";
import { useMarkerLinks } from "./markerLinks/useMarkerLinks";
import { MarkerStyling } from "./MarkerStyling";
import { appearance, DEFAULT_MARKERS, type Appearance } from "../visualization/markerStyle";
import { MarkerSpeed } from "./markerSpeed/MarkerSpeed";
import { prepareArcs } from "./segmentArc";
import { useFrameReview } from "./useFrameReview";
import { useRibbon } from "./ribbon/useRibbon";
import { RibbonTools } from "./ribbon/RibbonTools";
import type { Ribbon } from "./ribbon/range";
import { MarkerAnglePanel } from "./markerAngle/MarkerAnglePanel";
import { PathPlane } from "./pathPlane/Panel";
import { DIRECTIONS, scenePoints } from "./playback";
import { PositionSheet } from "./positionSheet/PositionSheet";
import { Button } from "../ui/Button";
import { EventComparison } from "./eventComparison/EventComparison";
import { Select } from "../ui/Select";
import { ErrorBoundary } from "../ui/ErrorBoundary";
import { PosePane } from "./PosePane";
import { DEFAULT_POSE } from "./poseTrail";
import type { KinematicsDocument } from "./kinematicsDocument";
import { CameraPanel } from "./camera/CameraPanel";
import { OrbitReady, type ReplayOrbit } from "./camera/viewpoint";
import { fitToScene, parseKinematicsDocument } from "./kinematicsDocument";
import {
  createLessonFocus,
  focusNeighborNames,
  ribbonHistory,
  setFocusMarker,
  switchAttention,
  toggleExtraLink,
  toggleGrid,
  type LessonFocusState,
} from "./lessonFocus";
import { PairedView, type DisplayPose } from "./pairedView/PairedView";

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
type LessonView = View & {
  focus: LessonFocusState;
  loopStart: number;
  onToggleGrid: () => void;
};

function Scene({ data, frame, position, links, start, end, displayPose, look, focus, loopStart, onToggleGrid, ribbon }: LessonView & {
  position: number;
  links: KinematicsDocument["joints"];
  start: number;
  end: number;
  displayPose: DisplayPose;
  look: Appearance;
  ribbon?: Ribbon;
}) {
  const place = useMemo(() => fitToScene(data), [data]);
  const sweep = useMemo(() => ribbon && { data, place, ...ribbon }, [data, place, ribbon]);
  const joints = links.map((joint, index) => ({
    ...joint,
    position: place(displayPose.points[index]),
    confidence: 1,
  }));
  const trails = [...new Set([focus.startMarker, focus.endMarker])].map((name) => {
    const index = data.joints.findIndex((joint) => joint.name === name);
    return {
      name,
      points: ribbonHistory(data.frames, index, frame, loopStart).map((point) => place(point)),
    };
  });
  const [orbit, setOrbit] = useState<ReplayOrbit | null>(null);
  const [centeredOn, centerOn] = useState<KinematicsDocument | null>(null);
  const centered = centeredOn === data;
  if (centeredOn && !centered) centerOn(null);
  const framing = useMemo(
    () => ({
      data, frame, place, start, end, centered,
      setCentered: (on: boolean) => centerOn(on ? data : null),
    }),
    [data, frame, place, start, end, centered],
  );
  const scene = (
    <div
      role="img"
      aria-label={position === frame
        ? `3D Skeleton: Frame ${frame + 1} of ${data.frames.length}`
        : `3D Skeleton: Between Frames ${frame + 1} and ${frame + 2}`}
      className={`relative h-80 overflow-hidden rounded [&>div]:h-[150%] md:h-96 ${centered ? "[&>div]:-translate-y-1/6" : ""}`}
    >
      {/* Crop below the floor by default. Center the visible crop on a selected target. */}
      <ErrorBoundary fallback="3D View Unavailable">
        <Suspense fallback="Loading 3D View…">
          <OrbitReady value={setOrbit}>
            <MocapSkeleton3D
              joints={joints}
              look={look}
              showGrid={focus.showGrid}
              focusedMarkers={[focus.startMarker, focus.endMarker]}
              extraLinks={focus.extraLinks}
              trails={trails}
              sweep={sweep}
            />
          </OrbitReady>
        </Suspense>
      </ErrorBoundary>
      <span className="pointer-events-none absolute top-3 left-3 rounded bg-black/85 px-2 py-1 text-xs font-medium text-white">
        {position === frame ? "Recorded" : "Interpolated"} · <span>{data.frame_rate_hz} Hz</span>
        {displayPose.arcLabel && ` · ${displayPose.arcLabel}`}
      </span>
      <label className="absolute bottom-3 left-3 flex min-h-11 items-center gap-2 rounded bg-black/85 px-2 py-1 text-xs font-medium text-white">
        <input type="checkbox" checked={focus.showGrid} onChange={onToggleGrid} />
        Show Grid
      </label>
    </div>
  );
  return (
    <div className="min-w-0 md:col-span-2">
      {scene}
      {orbit && <CameraPanel orbit={orbit} clip={data} framing={framing} />}
    </div>
  );
}

const Joints = memo(function Joints({ data, frame, focus, onToggleGrid }: LessonView) {
  const neighbors = new Set(focusNeighborNames(focus, data.joints));
  const focused = new Set([focus.startMarker, focus.endMarker]);
  return (
    <div className="flex h-80 flex-col md:h-96">
      <label className="flex min-h-11 items-center gap-2 px-1 text-sm">
        <input type="checkbox" checked={focus.showGrid} onChange={onToggleGrid} />
        Show Grid
      </label>
    <div
      role="region"
      aria-label="Joint Position Table"
      tabIndex={0}
      className="sidekick-focus-ring min-h-0 flex-1 overflow-auto tabular-nums [&_td]:p-1 [&_td]:whitespace-nowrap [&_th]:p-1 [&_th:first-child]:text-left [&_tr]:border-b [&_tr]:border-(--sidekick-color-border)"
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
            <tr key={name} data-focus={focused.has(name) ? "endpoint" : neighbors.has(name) ? "neighbour" : undefined}>
              <th scope="row" className={focused.has(name) || neighbors.has(name) ? "font-bold" : "font-normal"} children={name} />
              {data.frames[frame][index].map((value, axis) => (
                <td key={axis}>{value.toFixed(3)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
    </div>
  );
}, (a, b) => a.data === b.data && a.frame === b.frame && a.focus === b.focus);

const TABS = ["Scene", "Data", "Paired Views"];
const PAIRED = 2;

/** One choice for both layouts, so turning a phone keeps the paired views and their pin. */
function Views({ panels, paired, phone }: {
  panels: ReactNode[];
  paired: ReactNode;
  phone: boolean;
}) {
  const [active, setActive] = useState(0);
  const id = useId();
  const open = active === PAIRED;
  const recorded = phone ? panels[active] : <div className="grid grid-cols-3 gap-4">{panels}</div>;
  return (
    <>
      {phone ? <div
        role="tablist"
        aria-label="Kinematics Views"
        className="mb-3 flex"
        onKeyDown={({ key, currentTarget }) => {
          if (key !== "ArrowLeft" && key !== "ArrowRight") return;
          const step = key === "ArrowLeft" ? -1 : 1;
          const next = (active + step + TABS.length) % TABS.length;
          setActive(next);
          currentTarget.querySelectorAll("button")[next].focus();
        }}
      >
        {TABS.map((tab, index) => (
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
      </div> : <Button className="mb-2" variant="secondary" aria-pressed={open}
        onClick={() => setActive(open ? 0 : PAIRED)}>Paired Views</Button>}
      <div id={id} {...(phone && { role: "tabpanel", "aria-labelledby": id + active })}>
        {open ? paired : recorded}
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
          <label className="flex max-w-full flex-wrap items-center gap-2">
            Playback Direction
            <Select value={review.direction} className="min-w-0"
              onChange={(event) => adjust({ direction: DIRECTIONS[event.currentTarget.selectedIndex] })}>
              {DIRECTIONS.map((direction) => <option key={direction}>{direction}</option>)}
            </Select>
          </label>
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
          {smooth && review.linked && <label className="flex min-h-11 items-center gap-2 px-1">
            <input type="checkbox" checked={review.arcs}
              onChange={() => adjust({ arcs: !review.arcs })} />
            Segment Arcs
          </label>}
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
        Interpolated Scene · Smooth Motion applies to the orbit and paired views. Measurements follow the preceding recorded
        frame. Pause to inspect the recorded pose.
      </p>}
    </div>
  );
}

function LessonControls({ data, focus, onFocus }: {
  data: KinematicsDocument;
  focus: LessonFocusState;
  onFocus: (next: LessonFocusState) => void;
}) {
  const activeName = focus.active === "start" ? focus.startMarker : focus.endMarker;
  const neighbors = focusNeighborNames(focus, data.joints);
  const markerOptions = data.joints.map(({ name }) => <option key={name} value={name}>{name}</option>);
  return (
    <div className="mb-3 flex flex-wrap items-center gap-2 border-b border-token-border pb-3">
      <label className="flex items-center gap-2">
        Start Marker
        <Select aria-label="Start Marker" value={focus.startMarker}
          onChange={(event) => onFocus(setFocusMarker(focus, "start", event.target.value))}>
          {markerOptions}
        </Select>
      </label>
      <label className="flex items-center gap-2">
        End Marker
        <Select aria-label="End Marker" value={focus.endMarker}
          onChange={(event) => onFocus(setFocusMarker(focus, "end", event.target.value))}>
          {markerOptions}
        </Select>
      </label>
      <Button variant="secondary" onClick={() => onFocus(switchAttention(focus))}>
        Switch Focus
      </Button>
      <Button variant="secondary"
        onClick={() => onFocus(toggleExtraLink(focus, focus.startMarker, focus.endMarker))}>
        Toggle Endpoint Link
      </Button>
      <p className="w-full text-xs tabular-nums" aria-live="polite">
        Focus: {activeName} · Neighbours: {neighbors.join(", ") || "none"}
      </p>
    </div>
  );
}

function focusFor(data: KinematicsDocument): LessonFocusState {
  const names = data.joints.map((joint) => joint.name);
  return names.length >= 2
    ? createLessonFocus(names)
    : { markers: names, startMarker: names[0], endMarker: names[0], active: "start", showGrid: true, extraLinks: [] };
}

function Motion({ data }: { data: KinematicsDocument }) {
  const [pose, setPose] = useState({ data, settings: DEFAULT_POSE });
  if (pose.data !== data) setPose({ data, settings: DEFAULT_POSE });
  const phone = useSyncExternalStore(...PHONE);
  const reduced = useSyncExternalStore(...REDUCED_MOTION);
  const editor = useMarkerLinks(data.joints);
  const review = useFrameReview(data, reduced);
  const { frame, position, last, playing, press, setView, start, end } = review;
  const useArcs = review.smooth && review.arcs && !reduced;
  const sampleArcs = useMemo(() => useArcs ? prepareArcs(data) : null, [data, useArcs]);
  const estimate = position === frame ? undefined : sampleArcs?.(position);
  const fallback = estimate?.fallback ?? 0;
  const displayPose: DisplayPose = {
    points: estimate?.points ?? scenePoints(data.frames, position),
    arcLabel: !estimate
      ? null
      : fallback
        ? `Linear Fallback on ${fallback} ${fallback === 1 ? "Link" : "Links"}`
        : "Segment Arcs",
  };
  const tools = useRibbon(data, start, frame);
  const [saved, save] = useState({ data, style: DEFAULT_MARKERS, open: false });
  if (saved.data !== data) save({ data, style: DEFAULT_MARKERS, open: false });
  const style = saved.data === data ? saved.style : DEFAULT_MARKERS;
  const look = useMemo(() => appearance(editor.joints, style), [editor.joints, style]);
  // Preferences survive edits/panel switches; a replaced recording clears them (#17754).
  const [lesson, setLesson] = useState(() => ({ data, focus: focusFor(data) }));
  if (lesson.data !== data) setLesson({ data, focus: focusFor(data) });
  const focus = lesson.focus;
  const onFocus = (next: LessonFocusState) => setLesson({ data, focus: next });
  const view = {
    data,
    frame,
    position,
    look,
    displayPose,
    focus,
    loopStart: start,
    ribbon: tools.ribbon,
    onToggleGrid: () => onFocus(toggleGrid(focus)),
  };
  const rate = data.frame_rate_hz;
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
      <Scene {...view} links={editor.joints} start={start} end={end} />
    </PosePane>,
    <Joints key={1} {...view} />,
  ];
  return (
    <section aria-label="3D Kinematics" className={BOX}>
      <Views phone={phone} panels={panels} paired={
        <ErrorBoundary key="paired" fallback="Paired Views Unavailable">
          <PairedView data={data} frame={frame} position={position} displayPose={displayPose} />
        </ErrorBoundary>
      } />
      {data.joints.length >= 2 && (
        <div className="mt-3"><LessonControls data={data} focus={focus} onFocus={onFocus} /></div>
      )}
      <TimeRuler data={data} start={start} end={end} frame={frame} seek={review.seek}>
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
      </TimeRuler>
      <EventComparison data={data} frame={frame} />
      {last > 0 && <ReviewControls rate={data.frame_rate_hz} review={review} reduced={reduced} />}
      <RibbonTools {...tools} focus={(name) => save({ data, style: { ...style, focus: name }, open: true })} />
      <MarkerStyling
        data={data}
        style={style}
        neighbors={look.neighbors}
        open={saved.open}
        show={(open) => save({ ...saved, open })}
        update={(next) => save({ ...saved, style: next })}
      />
      {data.joints.length > 1 && <MarkerLinks editor={editor} />}
      {last > 0 && <MarkerSpeed data={data} frame={frame} start={start} end={end} seek={review.seek} />}
      <MarkerAnglePanel data={data} frame={frame} start={start} end={end} seek={review.seek} />
      {last >= 2 && <PathPlane data={data} start={start} end={end} frame={frame} seek={review.seek} />}
      <PositionSheet data={data} frame={frame} seek={(index) => setView({ data, frame: index })} />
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
