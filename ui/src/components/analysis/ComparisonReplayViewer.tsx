import { useMemo, useState } from 'react';

export interface ComparisonRunMeta {
  id: string;
  label: string;
}

export interface ComparisonProvenance {
  sourceRepo: string;
  upstreamCommit: string;
  allowlisted: boolean;
}

export interface ComparisonFrame {
  tS: number;
  trunkAngleDeg: [number, number];
  skeletons2d: [Array<[number, number]>, Array<[number, number]>];
}

export interface ComparisonReplayFixture {
  version: string;
  provenance: ComparisonProvenance;
  runs: [ComparisonRunMeta, ComparisonRunMeta];
  events: {
    topOfSwingS: number;
    impactS: number;
  };
  frames: ComparisonFrame[];
}

export interface ComparisonReplayViewerProps {
  fixture: ComparisonReplayFixture;
}

function findNearestFrameIndex(frames: ComparisonFrame[], targetS: number): number {
  if (frames.length === 0) {
    return 0;
  }
  let bestIdx = 0;
  let bestDiff = Math.abs(frames[0].tS - targetS);
  for (let i = 1; i < frames.length; i += 1) {
    const diff = Math.abs(frames[i].tS - targetS);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestIdx = i;
    }
  }
  return bestIdx;
}

/**
 * Rejects fixtures that cannot be rendered or previewed honestly.
 * Returns a message naming the offending field, or null when the fixture is valid.
 */
function validateFixture(fixture: ComparisonReplayFixture): string | null {
  if (!Array.isArray(fixture.runs) || fixture.runs.length !== 2) {
    return 'runs: expected two runs';
  }
  const [runA, runB] = fixture.runs;
  if (runA.id === runB.id) {
    return `runs: duplicate run id "${runA.id}"`;
  }
  if (fixture.provenance.allowlisted !== true) {
    return 'provenance.allowlisted must be true';
  }
  if (!Number.isFinite(fixture.events.topOfSwingS)) {
    return 'events.topOfSwingS must be a finite number';
  }
  if (!Number.isFinite(fixture.events.impactS)) {
    return 'events.impactS must be a finite number';
  }
  for (let i = 0; i < fixture.frames.length; i += 1) {
    const frame = fixture.frames[i];
    if (!Number.isFinite(frame.tS)) {
      return `frames[${i}].tS must be a finite number`;
    }
    if (!Number.isFinite(frame.trunkAngleDeg[0])) {
      return `frames[${i}].trunkAngleDeg[0] must be a finite number`;
    }
    if (!Number.isFinite(frame.trunkAngleDeg[1])) {
      return `frames[${i}].trunkAngleDeg[1] must be a finite number`;
    }
    const skeletonError = validateSkeletons(frame.skeletons2d, i);
    if (skeletonError !== null) {
      return skeletonError;
    }
  }
  return null;
}

/**
 * Each run needs a point list long enough to be drawn, and every skeleton
 * point must be an [x, y] pair of finite numbers: a missing run list, a NaN or
 * infinite coordinate makes the browser drop the polyline, so one run's
 * skeleton would vanish while the readout still looks valid.
 */
function validateSkeletons(skeletons: ComparisonFrame['skeletons2d'], i: number): string | null {
  for (let r = 0; r < 2; r += 1) {
    const points = skeletons[r];
    if (!Array.isArray(points) || points.length < 2) {
      return `frames[${i}].skeletons2d[${r}] must be a list of at least two points`;
    }
    for (let j = 0; j < points.length; j += 1) {
      const point = points[j];
      if (point.length !== 2 || !Number.isFinite(point[0]) || !Number.isFinite(point[1])) {
        return `frames[${i}].skeletons2d[${r}][${j}] must be a pair of finite numbers`;
      }
    }
  }
  return null;
}

function formatSignedDelta(delta: number): string {
  const sign = delta >= 0 ? '+' : '';
  return `${sign}${delta.toFixed(1)} deg`;
}

function toPolylinePoints(coords: Array<[number, number]>): string {
  return coords
    .map(([x, y]) => `${(100 + x * 80).toFixed(1)},${(140 - y * 100).toFixed(1)}`)
    .join(' ');
}

type MarkerEvent = 'topOfSwing' | 'impact';

export function ComparisonReplayViewer({ fixture }: ComparisonReplayViewerProps) {
  const [frameIndex, setFrameIndex] = useState(0);
  // The marker the user clicked. Event times rarely fall on the frame grid, so the
  // label must come from the click, not from comparing frame.tS to the event time.
  const [selectedEvent, setSelectedEvent] = useState<MarkerEvent | null>(null);
  const [showClaudePayload, setShowClaudePayload] = useState(false);

  const safeIndex = Math.min(Math.max(frameIndex, 0), Math.max(fixture.frames.length - 1, 0));
  const frame = fixture.frames[safeIndex];
  // A malformed `runs` list is a refusal, not a render: destructuring an absent
  // second run here would blank the component on `undefined.id` before
  // `validateFixture` can name the field.
  const [runA, runB]: Array<ComparisonRunMeta | undefined> = Array.isArray(fixture.runs)
    ? fixture.runs
    : [];

  const deltaDeg = frame ? frame.trunkAngleDeg[1] - frame.trunkAngleDeg[0] : 0;

  const eventTimeS =
    selectedEvent === 'impact'
      ? fixture.events.impactS
      : selectedEvent === 'topOfSwing'
        ? fixture.events.topOfSwingS
        : null;

  const jumpToEvent = (event: MarkerEvent) => {
    const targetS = event === 'impact' ? fixture.events.impactS : fixture.events.topOfSwingS;
    setFrameIndex(findNearestFrameIndex(fixture.frames, targetS));
    setSelectedEvent(event);
  };

  const handoffPayload = useMemo(
    () =>
      frame && runA && runB
        ? {
            event: selectedEvent ?? 'scrub',
            eventTimeS,
            timeS: frame.tS,
            anglesDeg: {
              [runA.id]: frame.trunkAngleDeg[0],
              [runB.id]: frame.trunkAngleDeg[1],
            },
            deltaDeg: Number(deltaDeg.toFixed(2)),
            provenance: fixture.provenance,
          }
        : null,
    [selectedEvent, eventTimeS, deltaDeg, fixture.provenance, frame, runA, runB],
  );

  const fixtureError = validateFixture(fixture);
  const refusal = fixtureError ?? (!runA || !runB ? 'runs: expected two runs' : null);
  if (refusal !== null || !runA || !runB) {
    return (
      <section aria-label="Comparison Replay Viewer">
        <p data-testid="fixture-refusal">Invalid replay fixture: {refusal}.</p>
      </section>
    );
  }

  if (!frame) {
    return (
      <section aria-label="Comparison Replay Viewer">
        <p>No replay frames available.</p>
      </section>
    );
  }

  return (
    <section
      aria-label="Comparison Replay Viewer"
      className="space-y-4 rounded border border-token-border bg-surface p-4"
    >
      <header className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-4 text-sm font-medium">
          <span className="text-token-text">{runA.label}</span>
          <span className="text-token-muted">{runB.label}</span>
        </div>
        <div className="flex items-center gap-2">
          <button type="button" onClick={() => jumpToEvent('topOfSwing')}>
            Top of Swing
          </button>
          <button type="button" onClick={() => jumpToEvent('impact')}>
            Impact
          </button>
        </div>
      </header>

      <svg
        data-testid="comparison-skeleton-svg"
        viewBox="0 0 200 160"
        className="h-48 w-full rounded bg-canvas"
      >
        <polyline
          fill="none"
          stroke="#38bdf8"
          strokeWidth="3"
          strokeOpacity="0.6"
          points={toPolylinePoints(frame.skeletons2d[0])}
        />
        <polyline
          fill="none"
          stroke="#f59e0b"
          strokeWidth="3"
          points={toPolylinePoints(frame.skeletons2d[1])}
        />
      </svg>

      <div className="flex items-center gap-3">
        <label htmlFor="comparison-scrubber" className="text-xs">
          t = {frame.tS.toFixed(2)}s
        </label>
        <input
          id="comparison-scrubber"
          type="range"
          min={0}
          max={fixture.frames.length - 1}
          value={safeIndex}
          onChange={(e) => {
            setFrameIndex(Number(e.target.value));
            setSelectedEvent(null);
          }}
          className="flex-1"
        />
        <span data-testid="frame-delta-deg" className="text-sm font-semibold">
          {formatSignedDelta(deltaDeg)}
        </span>
      </div>

      <div>
        <button type="button" onClick={() => setShowClaudePayload((prev) => !prev)}>
          Ask Claude about this frame
        </button>
        {showClaudePayload && handoffPayload && (
          <pre data-testid="claude-handoff-payload" className="mt-2 overflow-x-auto text-xs">
            {JSON.stringify(handoffPayload, null, 2)}
          </pre>
        )}
      </div>
    </section>
  );
}
