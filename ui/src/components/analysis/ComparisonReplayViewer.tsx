import { useId, useMemo, useState } from 'react';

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

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0;
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isFinitePair(value: unknown): value is [number, number] {
  return Array.isArray(value) && value.length === 2 && isFiniteNumber(value[0]) && isFiniteNumber(value[1]);
}

/** Collapses -0 to canonical +0 so readouts and payloads never emit "-0". */
function normalizeZero(value: number): number {
  return value === 0 ? 0 : value;
}

/** SVG projection of normalized skeleton coordinates onto the 200x160 viewBox. */
const PROJECTION_ORIGIN_X = 100;
const PROJECTION_ORIGIN_Y = 140;
const PROJECTION_SCALE_X = 80;
const PROJECTION_SCALE_Y = 100;

function findNearestFrameIndex(frames: ComparisonFrame[], targetS: number): number {
  if (!Array.isArray(frames) || frames.length === 0 || !Number.isFinite(targetS)) {
    throw new RangeError('findNearestFrameIndex requires non-empty frames and a finite targetS');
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
  const raw: unknown = fixture;
  if (!isRecord(raw)) {
    return 'fixture must be an object';
  }
  if (!isNonEmptyString(raw.version)) {
    return 'version must be a non-empty string';
  }
  if (!isRecord(raw.provenance)) {
    return 'provenance must be an object';
  }
  if (!isNonEmptyString(raw.provenance.sourceRepo)) {
    return 'provenance.sourceRepo must be a non-empty string';
  }
  if (!isNonEmptyString(raw.provenance.upstreamCommit)) {
    return 'provenance.upstreamCommit must be a non-empty string';
  }
  if (raw.provenance.allowlisted !== true) {
    return 'provenance.allowlisted must be true';
  }
  if (!Array.isArray(raw.runs) || raw.runs.length !== 2) {
    return 'runs: expected two runs';
  }
  const [runA, runB] = raw.runs as unknown[];
  if (!isRecord(runA) || !isRecord(runB)) {
    return 'runs: each run must be an object';
  }
  if (!isNonEmptyString(runA.id) || !isNonEmptyString(runA.label)) {
    return 'runs[0] must have non-empty string id and label';
  }
  if (!isNonEmptyString(runB.id) || !isNonEmptyString(runB.label)) {
    return 'runs[1] must have non-empty string id and label';
  }
  const trimmedIds = [runA.id.trim(), runB.id.trim()];
  if (trimmedIds[0] === trimmedIds[1]) {
    return `runs: duplicate run id "${runA.id}"`;
  }
  if (trimmedIds.includes('__proto__')) {
    return 'runs: run id "__proto__" is not allowed';
  }
  if (!isRecord(raw.events)) {
    return 'events must be an object';
  }
  if (!isFiniteNumber(raw.events.topOfSwingS)) {
    return 'events.topOfSwingS must be a finite number';
  }
  if (!isFiniteNumber(raw.events.impactS)) {
    return 'events.impactS must be a finite number';
  }
  if (!(raw.events.topOfSwingS < raw.events.impactS)) {
    return 'events.topOfSwingS must be before events.impactS';
  }
  if (!Array.isArray(raw.frames) || raw.frames.length === 0) {
    return 'frames: expected at least one frame';
  }
  let previousTS = -Infinity;
  for (let i = 0; i < raw.frames.length; i += 1) {
    const frame: unknown = raw.frames[i];
    if (!isRecord(frame)) {
      return `frames[${i}] must be an object`;
    }
    if (!isFiniteNumber(frame.tS)) {
      return `frames[${i}].tS must be a finite number`;
    }
    if (frame.tS < 0) {
      return `frames[${i}].tS must be >= 0`;
    }
    if (!(frame.tS > previousTS)) {
      return `frames[${i}].tS must be strictly increasing`;
    }
    previousTS = frame.tS;
    if (!Array.isArray(frame.trunkAngleDeg) || frame.trunkAngleDeg.length !== 2) {
      return `frames[${i}].trunkAngleDeg must be a pair of finite numbers`;
    }
    if (!isFiniteNumber(frame.trunkAngleDeg[0])) {
      return `frames[${i}].trunkAngleDeg[0] must be a finite number`;
    }
    if (!isFiniteNumber(frame.trunkAngleDeg[1])) {
      return `frames[${i}].trunkAngleDeg[1] must be a finite number`;
    }
    if (!Number.isFinite(frame.trunkAngleDeg[1] - frame.trunkAngleDeg[0])) {
      return `frames[${i}].trunkAngleDeg delta must be finite`;
    }
    const skeletonError = validateSkeletons(frame.skeletons2d, i);
    if (skeletonError !== null) {
      return skeletonError;
    }
  }
  const firstFrame = raw.frames[0] as Record<string, unknown>;
  const lastFrame = raw.frames[raw.frames.length - 1] as Record<string, unknown>;
  if (
    raw.events.topOfSwingS < (firstFrame.tS as number) ||
    raw.events.impactS > (lastFrame.tS as number)
  ) {
    return 'events must lie within the frame time range';
  }
  return null;
}

/**
 * Each run needs a point list long enough to be drawn, and every skeleton
 * point must be an [x, y] pair of finite numbers: a missing run list, a NaN or
 * infinite coordinate makes the browser drop the polyline, so one run's
 * skeleton would vanish while the readout still looks valid.
 */
function validateSkeletons(skeletons: unknown, i: number): string | null {
  if (!Array.isArray(skeletons)) {
    return `frames[${i}].skeletons2d must have exactly two run point lists`;
  }
  for (let r = 0; r < 2; r += 1) {
    const points: unknown = skeletons[r];
    if (!Array.isArray(points) || points.length < 2) {
      return `frames[${i}].skeletons2d[${r}] must be a list of at least two points`;
    }
    for (let j = 0; j < points.length; j += 1) {
      if (!isFinitePair(points[j])) {
        return `frames[${i}].skeletons2d[${r}][${j}] must be a pair of finite numbers`;
      }
      const [pointX, pointY] = points[j];
      const projectedX = PROJECTION_ORIGIN_X + pointX * PROJECTION_SCALE_X;
      const projectedY = PROJECTION_ORIGIN_Y - pointY * PROJECTION_SCALE_Y;
      // Number.prototype.toFixed switches to exponential notation at
      // magnitudes >= 1e21; an "8e+21" points entry is not a decimal
      // coordinate an SVG consumer must parse, so refuse it like overflow.
      if (
        !Number.isFinite(projectedX) ||
        !Number.isFinite(projectedY) ||
        Math.abs(projectedX) >= 1e21 ||
        Math.abs(projectedY) >= 1e21
      ) {
        return `frames[${i}].skeletons2d[${r}][${j}] must project to finite coordinates`;
      }
    }
  }
  if (skeletons.length !== 2) {
    return `frames[${i}].skeletons2d must have exactly two run point lists`;
  }
  return null;
}

function formatSignedDelta(delta: number): string {
  if (!Number.isFinite(delta)) {
    throw new RangeError('formatSignedDelta requires a finite delta');
  }
  const rounded = normalizeZero(Number(delta.toFixed(1)));
  const sign = rounded >= 0 ? '+' : '';
  return `${sign}${rounded.toFixed(1)} deg`;
}

function formatProjectionCoordinate(value: number): string {
  return normalizeZero(Number(value.toFixed(1))).toFixed(1);
}

function toPolylinePoints(coords: Array<[number, number]>): string {
  return coords
    .map(([x, y]) => {
      if (!Number.isFinite(x) || !Number.isFinite(y)) {
        throw new RangeError('toPolylinePoints requires finite coordinates');
      }
      const px = PROJECTION_ORIGIN_X + x * PROJECTION_SCALE_X;
      const py = PROJECTION_ORIGIN_Y - y * PROJECTION_SCALE_Y;
      return `${formatProjectionCoordinate(px)},${formatProjectionCoordinate(py)}`;
    })
    .join(' ');
}

type MarkerEvent = 'topOfSwing' | 'impact';

export function ComparisonReplayViewer({ fixture }: ComparisonReplayViewerProps) {
  const [frameIndex, setFrameIndex] = useState(0);
  // The marker the user clicked. Event times rarely fall on the frame grid, so the
  // label must come from the click, not from comparing frame.tS to the event time.
  const [selectedEvent, setSelectedEvent] = useState<MarkerEvent | null>(null);
  const [showClaudePayload, setShowClaudePayload] = useState(false);
  // Per-instance ids: two viewers on one page must not share a <title> id or a
  // scrubber label target, which would silently bind the second one to the first.
  const titleId = useId();
  const scrubberId = useId();

  // Reset transient UI state whenever a new fixture arrives so frame/event
  // selection from the previous fixture cannot leak into the handoff payload.
  const [previousFixture, setPreviousFixture] = useState(fixture);
  if (previousFixture !== fixture) {
    setPreviousFixture(fixture);
    setFrameIndex(0);
    setSelectedEvent(null);
    setShowClaudePayload(false);
  }

  // Validate before any field dereference: malformed runtime payloads must
  // render the refusal instead of throwing TypeError in derived state.
  const fixtureError = validateFixture(fixture);
  const isValid = fixtureError === null;
  const validFrames: ComparisonFrame[] = isValid && Array.isArray(fixture.frames) ? fixture.frames : [];
  const [runA, runB]: Array<ComparisonRunMeta | undefined> =
    isValid && Array.isArray(fixture.runs) ? fixture.runs : [];
  const validProvenance = isValid ? fixture.provenance : null;

  const rawIndex = Number.isFinite(frameIndex) ? Math.trunc(frameIndex) : 0;
  const safeIndex = Math.min(Math.max(rawIndex, 0), Math.max(validFrames.length - 1, 0));
  const frame: ComparisonFrame | undefined = validFrames[safeIndex];

  const deltaDeg = frame ? frame.trunkAngleDeg[1] - frame.trunkAngleDeg[0] : 0;

  const eventTimeS =
    !isValid || selectedEvent === null
      ? null
      : selectedEvent === 'impact'
        ? fixture.events.impactS
        : fixture.events.topOfSwingS;

  const jumpToEvent = (event: MarkerEvent) => {
    if (!isValid) {
      return;
    }
    const targetS = event === 'impact' ? fixture.events.impactS : fixture.events.topOfSwingS;
    setFrameIndex(findNearestFrameIndex(validFrames, targetS));
    setSelectedEvent(event);
  };

  const handoffPayload = useMemo(
    () =>
      isValid && frame && runA && runB && validProvenance
        ? {
            event: selectedEvent ?? 'scrub',
            eventTimeS,
            timeS: frame.tS,
            anglesDeg: {
              [runA.id]: frame.trunkAngleDeg[0],
              [runB.id]: frame.trunkAngleDeg[1],
            },
            deltaDeg: normalizeZero(Number(deltaDeg.toFixed(2))),
            // Only the typed provenance fields are ever sent in the preview;
            // extra runtime fields on the fixture object must not ride along.
            provenance: {
              sourceRepo: validProvenance.sourceRepo,
              upstreamCommit: validProvenance.upstreamCommit,
              allowlisted: validProvenance.allowlisted,
            },
          }
        : null,
    [selectedEvent, eventTimeS, deltaDeg, isValid, frame, runA, runB, validProvenance],
  );

  if (!isValid || !runA || !runB) {
    return (
      <section aria-label="Comparison Replay Viewer">
        <p data-testid="fixture-refusal">
          Invalid replay fixture: {fixtureError ?? 'runs: expected two runs'}.
        </p>
      </section>
    );
  }

  if (!frame) {
    return (
      <section aria-label="Comparison Replay Viewer">
        <p data-testid="fixture-refusal">Invalid replay fixture: frames: expected at least one frame.</p>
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
        role="img"
        aria-labelledby={titleId}
      >
        <title id={titleId}>Ghosted 2D skeleton overlay comparing both runs</title>
        <polyline
          fill="none"
          className="stroke-token-info"
          strokeWidth="3"
          strokeOpacity="0.6"
          points={toPolylinePoints(frame.skeletons2d[0])}
        />
        <polyline
          fill="none"
          className="stroke-token-warning"
          strokeWidth="3"
          points={toPolylinePoints(frame.skeletons2d[1])}
        />
      </svg>

      <div className="flex items-center gap-3">
        <label htmlFor={scrubberId} className="text-xs">
          t = {frame.tS.toFixed(2)}s
        </label>
        <input
          id={scrubberId}
          type="range"
          min={0}
          max={validFrames.length - 1}
          value={safeIndex}
          onChange={(e) => {
            const next = Number(e.target.value);
            setFrameIndex(Number.isFinite(next) ? Math.trunc(next) : 0);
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
