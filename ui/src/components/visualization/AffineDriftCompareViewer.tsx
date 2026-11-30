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
  if (typeof raw !== 'string' || raw.length === 0) {
    throw new Error(`Invalid AffineDrift fixture: ${where} must be a non-empty string`);
  }
  return raw;
};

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

function parseFrame(raw: unknown, runId: string, index: number): SkeletonFrame {
  if (!isRecord(raw)) {
    throw new Error(`Invalid AffineDrift fixture: ${runId}.frames[${index}] must be an object`);
  }
  const frame: SkeletonFrame = {};
  for (const [joint, value] of Object.entries(raw)) {
    if (!Array.isArray(value) || value.length !== 2) {
      throw new Error(
        `Invalid AffineDrift fixture: ${runId}.frames[${index}].${joint} must be an [x, y] pair`,
      );
    }
    frame[joint] = [
      needFiniteNumber(value[0], `${runId}.frames[${index}].${joint}[0]`),
      needFiniteNumber(value[1], `${runId}.frames[${index}].${joint}[1]`),
    ];
  }
  return frame;
}

function parseRun(
  raw: unknown,
  index: number,
  frameCount: number,
  bones: [string, string][],
): AffineDriftRun {
  const where = `runs[${index}]`;
  if (!isRecord(raw)) throw new Error(`Invalid AffineDrift fixture: ${where} must be an object`);
  const id = needNonEmptyString(raw.id, `${where}.id`);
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
      if (!frames[f][a] || !frames[f][b]) {
        throw new Error(
          `Invalid AffineDrift fixture: ${id}.frames[${f}] is missing joint ${frames[f][a] ? b : a} referenced by skeleton_bones`,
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
  if (!isRecord(raw.markers)) {
    throw new Error('Invalid AffineDrift fixture: markers must be an object');
  }
  const markers = {
    top_of_swing: parseMarker(raw.markers.top_of_swing, 'markers.top_of_swing', time_s),
    impact: parseMarker(raw.markers.impact, 'markers.impact', time_s),
  };
  const runs: [AffineDriftRun, AffineDriftRun] = [
    parseRun(raw.runs[0], 0, time_s.length, skeleton_bones),
    parseRun(raw.runs[1], 1, time_s.length, skeleton_bones),
  ];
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
  const [frameState, setFrameState] = useState<{
    source: AffineDriftCompareData;
    index: number;
  }>(() => ({ source: parsed, index: initialFrameIndex ?? parsed.markers.impact.frame_index }));
  if (frameState.source !== parsed) {
    // Frame index is data-relative; reset it when a new fixture arrives so a
    // stale index cannot silently clamp to the wrong frame.
    setFrameState({ source: parsed, index: initialFrameIndex ?? parsed.markers.impact.frame_index });
  }
  const setActiveFrameIndex = (index: number) => setFrameState({ source: parsed, index });
  const activeFrameIndex =
    frameState.source === parsed
      ? frameState.index
      : initialFrameIndex ?? parsed.markers.impact.frame_index;

  const frameCount = parsed.time_s.length;
  const clampedFrame = Math.max(0, Math.min(frameCount - 1, activeFrameIndex));
  const activeTime = parsed.time_s[clampedFrame];

  const impactIdx = parsed.markers.impact.frame_index;
  const topIdx = parsed.markers.top_of_swing.frame_index;
  const [runA, runB] = parsed.runs;

  const impactDelta = useMemo(() => {
    const angleA = runA.trunk_angle_deg[impactIdx];
    const angleB = runB.trunk_angle_deg[impactIdx];
    const diff = Math.abs(angleA - angleB);
    const largerRun = angleA >= angleB ? runA : runB;
    return { angleA, angleB, diff, largerRun };
  }, [runA, runB, impactIdx]);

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
              {impactDelta.diff.toFixed(1)} {parsed.units.angle}
            </strong>{' '}
            ({runA.label}: {impactDelta.angleA.toFixed(1)} vs {runB.label}: {impactDelta.angleB.toFixed(1)}{' '}
            {parsed.units.angle})
          </span>
        </div>
      </div>

      <div className="mb-3 flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => setActiveFrameIndex(topIdx)}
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
          onClick={() => setActiveFrameIndex(impactIdx)}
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
          t = {activeTime.toFixed(2)} {parsed.units.time}
        </span>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="rounded border border-token-border bg-canvas p-3">
          <div className="mb-2 flex items-center justify-between text-xs text-token-muted">
            <span>2D Ghosted Skeleton Overlay</span>
            <span>
              {runA.label}: {runA.trunk_angle_deg[clampedFrame].toFixed(1)} {parsed.units.angle} |{' '}
              {runB.label}: {runB.trunk_angle_deg[clampedFrame].toFixed(1)} {parsed.units.angle}
            </span>
          </div>
          <svg
            data-testid="skeleton-overlay-svg"
            viewBox="-0.85 -1.9 1.7 2.05"
            className="h-64 w-full"
            role="img"
            aria-label="Synchronized 2D skeleton comparison"
          >
            <line x1="-0.8" y1="0" x2="0.8" y2="0" stroke="currentColor" strokeOpacity="0.25" strokeWidth="0.01" />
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
                  strokeWidth="0.025"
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
                    <circle key={joint} cx={jx} cy={-jy} r="0.025" fill={style.stroke} fillOpacity={style.opacity} />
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
