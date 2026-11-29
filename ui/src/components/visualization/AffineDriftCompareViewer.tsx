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

/** Validate and parse an AffineDrift comparison fixture payload. */
function parseAffineDriftCompareData(raw: unknown): AffineDriftCompareData {
  if (!raw || typeof raw !== 'object') {
    throw new Error('Invalid AffineDrift fixture: expected object');
  }
  const obj = raw as Record<string, unknown>;
  if (obj.schema_version !== 'affinedrift_compare.v1') {
    throw new Error(
      `Unsupported schema_version "${String(obj.schema_version)}": expected "affinedrift_compare.v1"`,
    );
  }
  if (!Array.isArray(obj.runs) || obj.runs.length !== 2) {
    throw new Error('Invalid AffineDrift fixture: expected exactly 2 runs');
  }
  if (!Array.isArray(obj.time_s) || obj.time_s.length === 0) {
    throw new Error('Invalid AffineDrift fixture: expected non-empty time_s');
  }
  return obj as unknown as AffineDriftCompareData;
}

function buildTracePath(
  times: number[],
  values: number[],
  xScale: (t: number) => number,
  yScale: (v: number) => number,
): string {
  return times
    .map((t, i) => `${i === 0 ? 'M' : 'L'} ${xScale(t).toFixed(1)} ${yScale(values[i] ?? 0).toFixed(1)}`)
    .join(' ');
}

export function AffineDriftCompareViewer({
  data = defaultFixture,
  initialFrameIndex,
}: AffineDriftCompareViewerProps) {
  const parsed = useMemo(() => parseAffineDriftCompareData(data), [data]);
  const [activeFrameIndex, setActiveFrameIndex] = useState<number>(
    initialFrameIndex ?? parsed.markers.impact.frame_index,
  );

  const frameCount = parsed.time_s.length;
  const clampedFrame = Math.max(0, Math.min(frameCount - 1, activeFrameIndex));
  const activeTime = parsed.time_s[clampedFrame] ?? 0;

  const impactIdx = parsed.markers.impact.frame_index;
  const topIdx = parsed.markers.top_of_swing.frame_index;
  const [runA, runB] = parsed.runs;

  const impactDelta = useMemo(() => {
    const angleA = runA.trunk_angle_deg[impactIdx] ?? 0;
    const angleB = runB.trunk_angle_deg[impactIdx] ?? 0;
    const diff = Math.abs(angleA - angleB);
    const largerRun = angleA >= angleB ? runA : runB;
    return { angleA, angleB, diff, largerRun };
  }, [runA, runB, impactIdx]);

  const traceBounds = useMemo(() => {
    const tMin = parsed.time_s[0] ?? 0;
    const tMax = parsed.time_s[frameCount - 1] ?? 1;
    const allAngles = [...runA.trunk_angle_deg, ...runB.trunk_angle_deg];
    const minDeg = Math.floor(Math.min(...allAngles) - 2);
    const maxDeg = Math.ceil(Math.max(...allAngles) + 2);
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
              {runA.label}: {(runA.trunk_angle_deg[clampedFrame] ?? 0).toFixed(1)} {parsed.units.angle} |{' '}
              {runB.label}: {(runB.trunk_angle_deg[clampedFrame] ?? 0).toFixed(1)} {parsed.units.angle}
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
              const frame = run.frames[clampedFrame] ?? {};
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
                    const pA = frame[a];
                    const pB = frame[b];
                    if (!pA || !pB) return null;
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
            {[topIdx, impactIdx].map((mIdx) => {
              const mx = xScale(parsed.time_s[mIdx] ?? 0);
              return (
                <line
                  key={mIdx}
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
              const cy = yScale(run.trunk_angle_deg[clampedFrame] ?? 0);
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
