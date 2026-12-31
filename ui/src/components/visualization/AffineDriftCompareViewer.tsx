import { useMemo, useState } from 'react';
import defaultFixture from './fixtures/affineDriftCompare.v1.json';

export type JointCoord = [number, number];
export type SkeletonFrame = Record<string, JointCoord>;

export interface AffineDriftMarker {
  label: string;
  frame_index: number;
  time_s: number;
}

export interface AffineDriftRun {
  id: string;
  label: string;
  trunk_angle_deg: number[];
  frames: SkeletonFrame[];
}

export interface AffineDriftCompareData {
  schema_version: 'affinedrift_compare.v1';
  title: string;
  units: { angle: string; time: string; position: string };
  markers: {
    top_of_swing: AffineDriftMarker;
    impact: AffineDriftMarker;
  };
  skeleton_bones: [string, string][];
  time_s: number[];
  runs: [AffineDriftRun, AffineDriftRun];
}

export interface AffineDriftCompareViewerProps {
  data?: unknown;
  initialFrameIndex?: number;
}

const RUN_STYLES = [
  { stroke: '#2563eb', opacity: 0.95, dashArray: undefined },
  { stroke: '#d97706', opacity: 0.65, dashArray: '4 3' },
] as const;

/** Validate and parse an AffineDrift comparison fixture payload.
 *
 * DbC: every field the component dereferences is checked here, so render
 * sites dereference directly — a malformed fixture throws instead of
 * silently zero-filling (a fabricated 0 deg trunk angle is otherwise
 * indistinguishable from real data in the rendered trace).
 */
const isRecord = (raw: unknown): raw is Record<string, unknown> =>
  typeof raw === 'object' && raw !== null && !Array.isArray(raw);

const needFiniteNumber = (raw: unknown, where: string): number => {
  if (typeof raw !== 'number' || !Number.isFinite(raw)) {
    throw new Error(`Invalid AffineDrift fixture: ${where} must be a finite number`);
  }
  return raw;
};

const needNonEmptyString = (raw: unknown, where: string): string => {
  if (typeof raw !== 'string' || raw.trim().length === 0) {
    throw new Error(`Invalid AffineDrift fixture: ${where} must be a non-empty string`);
  }
  return raw;
};

/** Collapses -0 to canonical +0 so payloads never emit "-0". */
const normalizeZero = (value: number): number => (value === 0 ? 0 : value);

/** `toFixed` that never prints "-0.0" for a value that rounds to zero. */
const formatFixed = (value: number, digits: number): string =>
  normalizeZero(Number(value.toFixed(digits))).toFixed(digits);

type MarkerEvent = 'topOfSwing' | 'impact';
type HandoffEvent = MarkerEvent | 'scrub';

/** Index of the sample closest to `instant`; ties resolve to the earlier sample.
 * Relies on `frameTimes` strictly increasing, which parsing now guarantees. */
const nearestSampleIndex = (frameTimes: number[], instant: number): number => {
  let best = 0;
  let bestGap = Math.abs(frameTimes[0] - instant);
  for (let i = 1; i < frameTimes.length; i += 1) {
    const gap = Math.abs(frameTimes[i] - instant);
    if (gap < bestGap) {
      best = i;
      bestGap = gap;
    }
  }
  return best;
};

/** DbC: the frame the caller asks to open on must name a frame. Out-of-range
 * used to clamp silently, so a stale index showed the last frame of a capture
 * while the reader believed their own selection, and a fractional index fell
 * through to `frames[2.5]` — a TypeError on undefined, not an error message. */
function needInitialFrame(value: number, frameCount: number): number {
  if (!Number.isInteger(value) || value < 0 || value >= frameCount) {
    throw new Error(
      `Invalid AffineDrift viewer prop: initialFrameIndex ${value} names no frame of the ${frameCount}-frame fixture`,
    );
  }
  return value;
}

/** Round a viewport edge away from the subject so the emitted viewBox stays short. */
const roundOutward = (value: number, direction: -1 | 1): number =>
  direction === -1 ? Math.floor(value * 1e4) / 1e4 : Math.ceil(value * 1e4) / 1e4;

/** Frame the 2D overlay from the fixture's own joint coordinates.
 *
 * The literal this replaces was an undeclared camera: it only ever fitted the
 * pilot fixture, so a fixture exported in centimetres drew its whole skeleton
 * off-canvas and any reach past x = ±0.85 clipped — while every numeric panel
 * kept reporting normally, so nothing told the reader the picture was empty.
 */
function skeletonViewport(runs: readonly AffineDriftRun[]) {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const run of runs) {
    for (const frame of run.frames) {
      for (const [x, y] of Object.values(frame)) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (!Number.isFinite(minX)) {
    // A fixture with no joints at all still needs a drawable box.
    minX = -0.5;
    maxX = 0.5;
    minY = 0;
    maxY = 1.8;
  }
  const span = Math.max(maxX - minX, maxY - minY);
  const pad = span > 0 ? span * 0.06 : Math.max(Math.abs(maxY) * 0.1, 0.25);
  const left = roundOutward(minX - pad, -1);
  const right = roundOutward(maxX + pad, 1);
  // The overlay negates model y, so the tallest joint sits on the top edge.
  const top = roundOutward(-(maxY + pad), -1);
  const bottom = roundOutward(-(minY - pad), 1);
  return {
    left,
    right,
    width: right - left,
    viewBox: `${left} ${top} ${right - left} ${bottom - top}`,
    // The reference plane is where the swing's lowest point actually lands, not
    // wherever the fixture happens to have put its origin.
    groundY: -minY,
  };
}

function parseFrame(raw: unknown, runId: string, index: number): SkeletonFrame {
  if (!isRecord(raw)) {
    throw new Error(`Invalid AffineDrift fixture: ${runId}.frames[${index}] must be an object`);
  }
  const frame: SkeletonFrame = {};
  for (const [joint, value] of Object.entries(raw)) {
    // Assigning frame['__proto__'] would set the prototype instead of storing
    // the joint, so the point would silently vanish from the overlay.
    if (joint.trim().length === 0 || joint.trim() === '__proto__') {
      throw new Error(
        `Invalid AffineDrift fixture: ${runId}.frames[${index}].${joint} must be a non-empty joint name other than "__proto__"`,
      );
    }
    if (!Array.isArray(value) || value.length !== 2) {
      throw new Error(
        `Invalid AffineDrift fixture: ${runId}.frames[${index}].${joint} must be an [x, y] pair`,
      );
    }
    const jointX = needFiniteNumber(value[0], `${runId}.frames[${index}].${joint}[0]`);
    const jointY = needFiniteNumber(value[1], `${runId}.frames[${index}].${joint}[1]`);
    // At magnitudes >= 1e21, toFixed switches to exponential notation and the
    // padded viewport bounds overflow, so the skeleton cannot be drawn as
    // decimal coordinates; refuse rather than rendering a vanished polyline.
    if (Math.abs(jointX) >= 1e21 || Math.abs(jointY) >= 1e21) {
      throw new Error(
        `Invalid AffineDrift fixture: ${runId}.frames[${index}].${joint} must project to finite coordinates`,
      );
    }
    frame[joint] = [jointX, jointY];
  }
  return frame;
}

/** Own keys only: "constructor" and friends must not count as sampled joints. */
const hasJoint = (frame: SkeletonFrame, joint: string): boolean =>
  Object.prototype.hasOwnProperty.call(frame, joint);

function parseRun(
  raw: unknown,
  index: number,
  frameCount: number,
  bones: [string, string][],
): AffineDriftRun {
  const where = `runs[${index}]`;
  if (!isRecord(raw)) throw new Error(`Invalid AffineDrift fixture: ${where} must be an object`);
  const id = needNonEmptyString(raw.id, `${where}.id`);
  if (id.trim() === '__proto__') {
    throw new Error(`Invalid AffineDrift fixture: ${where}.id "${id}" is not allowed`);
  }
  const label = needNonEmptyString(raw.label, `${where}.label`);
  if (!Array.isArray(raw.trunk_angle_deg) || raw.trunk_angle_deg.length !== frameCount) {
    throw new Error(
      `Invalid AffineDrift fixture: ${where}.trunk_angle_deg must hold exactly ${frameCount} values`,
    );
  }
  if (!Array.isArray(raw.frames) || raw.frames.length !== frameCount) {
    throw new Error(
      `Invalid AffineDrift fixture: ${where}.frames must hold exactly ${frameCount} frames`,
    );
  }
  const trunkAngleDeg = raw.trunk_angle_deg.map((v, i) =>
    needFiniteNumber(v, `${where}.trunk_angle_deg[${i}]`),
  );
  const frames = raw.frames.map((frame, f) => parseFrame(frame, id, f));
  for (let f = 0; f < frames.length; f += 1) {
    for (const [a, b] of bones) {
      if (!hasJoint(frames[f], a) || !hasJoint(frames[f], b)) {
        throw new Error(
          `Invalid AffineDrift fixture: ${id}.frames[${f}] is missing joint ${hasJoint(frames[f], a) ? b : a} referenced by skeleton_bones`,
        );
      }
    }
  }
  return { id, label, trunk_angle_deg: trunkAngleDeg, frames };
}

function parseMarker(raw: unknown, name: string, frameTimes: number[]): AffineDriftMarker {
  if (!isRecord(raw)) throw new Error(`Invalid AffineDrift fixture: ${name} must be an object`);
  const frameCount = frameTimes.length;
  const frameIndex = needFiniteNumber(raw.frame_index, `${name}.frame_index`);
  if (!Number.isInteger(frameIndex) || frameIndex < 0 || frameIndex >= frameCount) {
    throw new Error(
      `Invalid AffineDrift fixture: ${name}.frame_index ${frameIndex} is outside the ${frameCount}-frame fixture`,
    );
  }
  const time_s = needFiniteNumber(raw.time_s, `${name}.time_s`);
  if (time_s < frameTimes[0] || time_s > frameTimes[frameCount - 1]) {
    throw new Error(
      `Invalid AffineDrift fixture: ${name}.time_s ${time_s} is outside the sampled range ${frameTimes[0]}..${frameTimes[frameCount - 1]}`,
    );
  }
  // Guides render at frameTimes[frame_index], so a declared time belonging to
  // another sample would draw the marker at one instant while the fixture
  // names a different one. Cross-checked instead of silently dropped.
  const nearest = nearestSampleIndex(frameTimes, time_s);
  if (nearest !== frameIndex) {
    throw new Error(
      `Invalid AffineDrift fixture: ${name}.time_s ${time_s} is sample ${nearest} (${frameTimes[nearest]}), not frame_index ${frameIndex} (${frameTimes[frameIndex]})`,
    );
  }
  return {
    label: needNonEmptyString(raw.label, `${name}.label`),
    frame_index: frameIndex,
    time_s,
  };
}

function parseAffineDriftCompareData(raw: unknown): AffineDriftCompareData {
  if (!isRecord(raw)) {
    throw new Error('Invalid AffineDrift fixture: expected object');
  }
  if (raw.schema_version !== 'affinedrift_compare.v1') {
    throw new Error(
      `Unsupported schema_version "${String(raw.schema_version)}": expected "affinedrift_compare.v1"`,
    );
  }
  if (!Array.isArray(raw.runs) || raw.runs.length !== 2) {
    throw new Error('Invalid AffineDrift fixture: expected exactly 2 runs');
  }
  if (!Array.isArray(raw.time_s) || raw.time_s.length === 0) {
    throw new Error('Invalid AffineDrift fixture: expected non-empty time_s');
  }
  const time_s = raw.time_s.map((v, i) => needFiniteNumber(v, `time_s[${i}]`));
  // The trace axis takes its bounds from time_s[0] and time_s[last], so an
  // unordered series inverts xScale and silently mirrors the capture.
  for (let i = 1; i < time_s.length; i += 1) {
    if (time_s[i] <= time_s[i - 1]) {
      throw new Error(
        `Invalid AffineDrift fixture: time_s must strictly increase, but time_s[${i}] ${time_s[i]} follows time_s[${i - 1}] ${time_s[i - 1]}`,
      );
    }
  }
  // A strictly increasing series of finite samples can still span Infinity
  // (e.g. -1e308..1e308); the trace axis divides by that range.
  if (!Number.isFinite(time_s[time_s.length - 1] - time_s[0])) {
    throw new Error('Invalid AffineDrift fixture: time_s range must be finite');
  }
  const title = needNonEmptyString(raw.title, 'title');
  if (!isRecord(raw.units)) {
    throw new Error('Invalid AffineDrift fixture: units must be an object');
  }
  const units = {
    angle: needNonEmptyString(raw.units.angle, 'units.angle'),
    time: needNonEmptyString(raw.units.time, 'units.time'),
    position: needNonEmptyString(raw.units.position, 'units.position'),
  };
  if (!Array.isArray(raw.skeleton_bones)) {
    throw new Error('Invalid AffineDrift fixture: skeleton_bones must be an array');
  }
  const skeleton_bones: [string, string][] = raw.skeleton_bones.map((bone, i) => {
    if (!Array.isArray(bone) || bone.length !== 2) {
      throw new Error(
        `Invalid AffineDrift fixture: skeleton_bones[${i}] must be a [joint, joint] pair`,
      );
    }
    return [
      needNonEmptyString(bone[0], `skeleton_bones[${i}][0]`),
      needNonEmptyString(bone[1], `skeleton_bones[${i}][1]`),
    ];
  });
  // A bone stated twice draws twice (doubling its stroke opacity) and repeats
  // the React key of its own line; direction carries no meaning for a segment.
  const seenBones = new Set<string>();
  for (const [from, to] of skeleton_bones) {
    const key = JSON.stringify([from, to].sort());
    if (seenBones.has(key)) {
      throw new Error(
        `Invalid AffineDrift fixture: skeleton_bones states the ${from} <-> ${to} bone more than once`,
      );
    }
    seenBones.add(key);
  }
  if (!isRecord(raw.markers)) {
    throw new Error('Invalid AffineDrift fixture: markers must be an object');
  }
  const markers = {
    top_of_swing: parseMarker(raw.markers.top_of_swing, 'markers.top_of_swing', time_s),
    impact: parseMarker(raw.markers.impact, 'markers.impact', time_s),
  };
  // Same event order the exporter guarantees; a 1-frame capture has one sample
  // for both markers.
  if (time_s.length > 1 && markers.top_of_swing.frame_index >= markers.impact.frame_index) {
    throw new Error(
      'Invalid AffineDrift fixture: markers.top_of_swing must precede markers.impact',
    );
  }
  const runs: [AffineDriftRun, AffineDriftRun] = [
    parseRun(raw.runs[0], 0, time_s.length, skeleton_bones),
    parseRun(raw.runs[1], 1, time_s.length, skeleton_bones),
  ];
  // The run id keys both the skeleton group and the trace group and names each
  // trace path, so two runs sharing one id draw duplicate React keys: React
  // drops or duplicates a child on the next re-render, which for a scrub is
  // exactly when the two runs must stay distinguishable.
  if (runs[0].id.trim() === runs[1].id.trim()) {
    throw new Error(
      `Invalid AffineDrift fixture: runs[1].id "${runs[1].id}" duplicates runs[0].id; the two runs must be addressable separately`,
    );
  }
  // Each angle is finite on its own, but a pair such as -1e308 / 1e308 makes
  // the rendered delta Infinity; the trace bounds overflow the same way.
  for (let f = 0; f < time_s.length; f += 1) {
    const delta = runs[1].trunk_angle_deg[f] - runs[0].trunk_angle_deg[f];
    if (!Number.isFinite(delta)) {
      throw new Error(`Invalid AffineDrift fixture: trunk_angle_deg delta at frame ${f} must be finite`);
    }
  }
  let minAngle = Infinity;
  let maxAngle = -Infinity;
  for (const run of runs) {
    for (const angle of run.trunk_angle_deg) {
      if (angle < minAngle) minAngle = angle;
      if (angle > maxAngle) maxAngle = angle;
    }
  }
  if (!Number.isFinite(maxAngle - minAngle)) {
    throw new Error('Invalid AffineDrift fixture: trunk_angle_deg range must be finite');
  }
  return {
    schema_version: 'affinedrift_compare.v1',
    title,
    units,
    markers,
    skeleton_bones,
    time_s,
    runs,
  };
}

function buildTracePath(
  times: number[],
  values: number[],
  xScale: (t: number) => number,
  yScale: (v: number) => number,
): string {
  return times
    .map((t, i) => `${i === 0 ? 'M' : 'L'} ${xScale(t).toFixed(1)} ${yScale(values[i]).toFixed(1)}`)
    .join(' ');
}

export function AffineDriftCompareViewer({
  data = defaultFixture,
  initialFrameIndex,
}: AffineDriftCompareViewerProps) {
  const parsed = useMemo(() => parseAffineDriftCompareData(data), [data]);
  const initialFrame =
    initialFrameIndex === undefined
      ? parsed.markers.impact.frame_index
      : needInitialFrame(initialFrameIndex, parsed.time_s.length);
  const [frameState, setFrameState] = useState<{
    source: AffineDriftCompareData;
    index: number;
    event: HandoffEvent;
    showPayload: boolean;
  }>(() => ({ source: parsed, index: initialFrame, event: 'scrub', showPayload: false }));
  if (frameState.source !== parsed) {
    // Frame index is data-relative; reset it when a new fixture arrives so a
    // stale index cannot silently clamp to the wrong frame. The handoff event
    // and preview are reset with it so they cannot leak across fixtures.
    setFrameState({ source: parsed, index: initialFrame, event: 'scrub', showPayload: false });
  }
  const setActiveFrameIndex = (index: number, event: HandoffEvent = 'scrub') =>
    setFrameState({ source: parsed, index, event, showPayload: frameState.showPayload });
  const activeFrameIndex = frameState.source === parsed ? frameState.index : initialFrame;
  const selectedEvent: HandoffEvent = frameState.source === parsed ? frameState.event : 'scrub';
  const showPayload = frameState.source === parsed ? frameState.showPayload : false;

  const frameCount = parsed.time_s.length;
  const clampedFrame = Math.max(0, Math.min(frameCount - 1, activeFrameIndex));
  const activeTime = parsed.time_s[clampedFrame];

  const impactIdx = parsed.markers.impact.frame_index;
  const topIdx = parsed.markers.top_of_swing.frame_index;
  const [runA, runB] = parsed.runs;

  // Opt-in, transparent handoff preview: only the typed fields below are
  // ever shown, and nothing is sent anywhere (zero hidden model calls).
  const handoffPayload = useMemo(
    () => ({
      event: selectedEvent,
      eventTimeS:
        selectedEvent === 'impact'
          ? parsed.markers.impact.time_s
          : selectedEvent === 'topOfSwing'
            ? parsed.markers.top_of_swing.time_s
            : null,
      timeS: activeTime,
      frameIndex: clampedFrame,
      anglesDeg: {
        [runA.id]: runA.trunk_angle_deg[clampedFrame],
        [runB.id]: runB.trunk_angle_deg[clampedFrame],
      },
      deltaDeg: normalizeZero(
        Number((runB.trunk_angle_deg[clampedFrame] - runA.trunk_angle_deg[clampedFrame]).toFixed(2)),
      ),
    }),
    [selectedEvent, parsed, activeTime, clampedFrame, runA, runB],
  );

  const impactDelta = useMemo(() => {
    const angleA = runA.trunk_angle_deg[impactIdx];
    const angleB = runB.trunk_angle_deg[impactIdx];
    const diff = Math.abs(angleA - angleB);
    const largerRun = angleA >= angleB ? runA : runB;
    return { angleA, angleB, diff, largerRun };
  }, [runA, runB, impactIdx]);

  const skeletonView = useMemo(() => skeletonViewport(parsed.runs), [parsed.runs]);

  const traceBounds = useMemo(() => {
    const tMin = parsed.time_s[0];
    const tMax = parsed.time_s[frameCount - 1];
    const allAngles = [...runA.trunk_angle_deg, ...runB.trunk_angle_deg];
    // reduce, not Math.min(...allAngles): a spread of a full capture overflows
    // the argument stack.
    let minAngle = allAngles[0];
    let maxAngle = allAngles[0];
    for (const angle of allAngles) {
      if (angle < minAngle) minAngle = angle;
      if (angle > maxAngle) maxAngle = angle;
    }
    const minDeg = Math.floor(minAngle - 2);
    const maxDeg = Math.ceil(maxAngle + 2);
    // A strictly increasing time_s leaves tMax === tMin only for a 1-frame fixture.
    return { tMin, tMax: tMax === tMin ? tMin + 1 : tMax, minDeg, maxDeg: maxDeg === minDeg ? minDeg + 1 : maxDeg };
  }, [parsed.time_s, frameCount, runA.trunk_angle_deg, runB.trunk_angle_deg]);

  const plotW = 360;
  const plotH = 160;
  const padL = 36;
  const padR = 14;
  const padT = 16;
  const padB = 28;

  const xScale = (t: number) =>
    padL + ((t - traceBounds.tMin) / (traceBounds.tMax - traceBounds.tMin)) * (plotW - padL - padR);
  const yScale = (deg: number) =>
    plotH - padB - ((deg - traceBounds.minDeg) / (traceBounds.maxDeg - traceBounds.minDeg)) * (plotH - padT - padB);

  return (
    <section className="rounded-lg border border-token-border bg-surface p-4 text-token-text">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-token-text">{parsed.title}</h2>
          <p className="text-xs text-token-muted">
            Units: angle ({parsed.units.angle}), time ({parsed.units.time}), position ({parsed.units.position})
          </p>
        </div>
        <div
          data-testid="impact-delta-readout"
          className="rounded border border-token-border bg-surface-raised px-3 py-2 text-xs"
        >
          <span className="font-semibold text-token-text">Impact Trunk Angle Delta: </span>
          <span className="font-semibold text-warning">{impactDelta.largerRun.label}</span>
          <span className="text-token-muted">
            {' '}is larger by{' '}
            <strong className="text-token-text">
              {formatFixed(impactDelta.diff, 1)} {parsed.units.angle}
            </strong>{' '}
            ({runA.label}: {formatFixed(impactDelta.angleA, 1)} vs {runB.label}: {formatFixed(impactDelta.angleB, 1)}{' '}
            {parsed.units.angle})
          </span>
        </div>
      </div>

      <div className="mb-3 flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => setActiveFrameIndex(topIdx, 'topOfSwing')}
          className={`rounded border border-token-border px-3 py-1.5 text-xs font-medium ${
            clampedFrame === topIdx
              ? 'bg-primary text-white'
              : 'bg-surface-raised text-token-text hover:bg-surface-muted'
          }`}
        >
          {parsed.markers.top_of_swing.label}
        </button>
        <button
          type="button"
          onClick={() => setActiveFrameIndex(impactIdx, 'impact')}
          className={`rounded border border-token-border px-3 py-1.5 text-xs font-medium ${
            clampedFrame === impactIdx
              ? 'bg-primary text-white'
              : 'bg-surface-raised text-token-text hover:bg-surface-muted'
          }`}
        >
          {parsed.markers.impact.label}
        </button>
        <label className="flex flex-1 items-center gap-2 text-xs text-token-muted">
          <span>Scrub</span>
          <input
            type="range"
            aria-label="Frame scrub slider"
            min={0}
            max={frameCount - 1}
            value={clampedFrame}
            onChange={(e) => setActiveFrameIndex(Number(e.target.value))}
            className="w-full accent-primary"
          />
        </label>
        <span data-testid="active-time-readout" className="text-xs font-mono text-token-text">
          t = {formatFixed(activeTime, 2)} {parsed.units.time}
        </span>
      </div>

      <div className="mb-3">
        <button
          type="button"
          onClick={() =>
            setFrameState({
              source: parsed,
              index: activeFrameIndex,
              event: selectedEvent,
              showPayload: !showPayload,
            })
          }
          className="rounded border border-token-border bg-surface-raised px-3 py-1.5 text-xs font-medium text-token-text hover:bg-surface-muted"
        >
          Ask Claude about this frame
        </button>
        {showPayload && (
          <pre
            data-testid="claude-handoff-payload"
            className="mt-2 overflow-x-auto rounded border border-token-border bg-surface-raised p-2 text-xs text-token-text"
          >
            {JSON.stringify(handoffPayload, null, 2)}
          </pre>
        )}
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="rounded border border-token-border bg-canvas p-3">
          <div className="mb-2 flex items-center justify-between text-xs text-token-muted">
            <span>2D Ghosted Skeleton Overlay</span>
            <span>
              {runA.label}: {formatFixed(runA.trunk_angle_deg[clampedFrame], 1)} {parsed.units.angle} |{' '}
              {runB.label}: {formatFixed(runB.trunk_angle_deg[clampedFrame], 1)} {parsed.units.angle}
            </span>
          </div>
          <svg
            data-testid="skeleton-overlay-svg"
            viewBox={skeletonView.viewBox}
            className="h-64 w-full"
            role="img"
            aria-label="Synchronized 2D skeleton comparison"
          >
            {/* Widths are model units, so they follow the viewport or a fixture
                in larger units would draw hairlines. */}
            <line
              data-testid="skeleton-ground-line"
              x1={skeletonView.left}
              y1={skeletonView.groundY}
              x2={skeletonView.right}
              y2={skeletonView.groundY}
              stroke="currentColor"
              strokeOpacity="0.25"
              strokeWidth={skeletonView.width * 0.007}
            />
            {parsed.runs.map((run, idx) => {
              const frame = run.frames[clampedFrame];
              const style = RUN_STYLES[idx] ?? RUN_STYLES[0];
              return (
                <g
                  key={run.id}
                  data-testid={`skeleton-run-${run.id}`}
                  stroke={style.stroke}
                  strokeOpacity={style.opacity}
                  strokeDasharray={style.dashArray}
                  strokeWidth={skeletonView.width * 0.018}
                  strokeLinecap="round"
                >
                  {parsed.skeleton_bones.map(([a, b]) => {
                    // The parser rejects any frame missing a joint referenced by
                    // skeleton_bones, so these dereferences are total.
                    const pA = frame[a];
                    const pB = frame[b];
                    return <line key={`${a}-${b}`} x1={pA[0]} y1={-pA[1]} x2={pB[0]} y2={-pB[1]} />;
                  })}
                  {Object.entries(frame).map(([joint, [jx, jy]]) => (
                    <circle
                      key={joint}
                      cx={jx}
                      cy={-jy}
                      r={skeletonView.width * 0.017}
                      fill={style.stroke}
                      fillOpacity={style.opacity}
                    />
                  ))}
                </g>
              );
            })}
          </svg>
        </div>

        <div className="rounded border border-token-border bg-canvas p-3">
          <div className="mb-2 flex items-center justify-between text-xs text-token-muted">
            <span>Trunk Angle Trace ({parsed.units.angle})</span>
            <span>
              Solid: {runA.label} | Dashed: {runB.label}
            </span>
          </div>
          <svg
            data-testid="trunk-trace-svg"
            viewBox={`0 0 ${plotW} ${plotH}`}
            className="h-64 w-full"
            role="img"
            aria-label="Aligned trunk angle time series"
          >
            {[topIdx, impactIdx].map((mIdx, slot) => {
              const mx = xScale(parsed.time_s[mIdx]);
              return (
                <line
                  key={`${slot}-${mIdx}`}
                  x1={mx}
                  y1={padT}
                  x2={mx}
                  y2={plotH - padB}
                  stroke="currentColor"
                  strokeOpacity="0.3"
                  strokeDasharray="2 2"
                />
              );
            })}
            <line
              data-testid="trace-cursor"
              x1={xScale(activeTime)}
              y1={padT}
              x2={xScale(activeTime)}
              y2={plotH - padB}
              stroke="#16a34a"
              strokeWidth="1.5"
            />
            {parsed.runs.map((run, idx) => {
              const style = RUN_STYLES[idx] ?? RUN_STYLES[0];
              const d = buildTracePath(parsed.time_s, run.trunk_angle_deg, xScale, yScale);
              const cy = yScale(run.trunk_angle_deg[clampedFrame]);
              return (
                <g key={run.id}>
                  <path
                    data-testid={`trace-line-${run.id}`}
                    d={d}
                    fill="none"
                    stroke={style.stroke}
                    strokeWidth="2"
                    strokeDasharray={style.dashArray}
                  />
                  <circle cx={xScale(activeTime)} cy={cy} r="3.5" fill={style.stroke} />
                </g>
              );
            })}
          </svg>
        </div>
      </div>
    </section>
  );
}

export default AffineDriftCompareViewer;
