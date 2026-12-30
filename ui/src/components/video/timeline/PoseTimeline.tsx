import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { locate, type Detection, type usePosePlayback } from './playback';

type Playback = ReturnType<typeof usePosePlayback>;

function ConfidenceRail({ poses, clock }: { poses: Detection[]; clock: Playback }) {
  const start = poses[0].timestamp;
  const end = poses[poses.length - 1].timestamp;
  const fraction = (time: number) =>
    end === start ? 0.5 : Math.max(0, Math.min(1, (time - start) / (end - start)));
  const shortcuts: Record<string, number> = {
    ArrowLeft: clock.previous,
    ArrowDown: clock.previous,
    ArrowRight: clock.next,
    ArrowUp: clock.next,
    Home: 0,
    End: poses.length - 1,
  };
  const active = poses[clock.index];
  return (
    <div className="relative h-12 rounded-md bg-surface-muted ring-inset focus-within:ring-2 focus-within:ring-primary">
      <svg
        className="absolute inset-x-2 top-1 h-10 w-[calc(100%-1rem)] overflow-visible"
        aria-hidden="true"
      >
        {poses.map((pose, i) => {
          const x = fraction(pose.timestamp) * 100 + '%';
          const confidence = Number.isFinite(pose.confidence)
            ? Math.max(0, Math.min(1, pose.confidence))
            : 0;
          return (
            <line
              key={pose.timestamp}
              x1={x}
              x2={x}
              y1="36"
              y2={34 - 30 * confidence}
              strokeWidth={i === clock.index ? 5 : 2.5}
              className={i === clock.index ? 'stroke-current' : 'stroke-primary'}
              strokeLinecap="round"
            />
          );
        })}
        <line
          x1={fraction(clock.time) * 100 + '%'}
          x2={fraction(clock.time) * 100 + '%'}
          y1="0"
          y2="40"
          stroke="currentColor"
          strokeWidth="1.5"
          strokeDasharray={active ? undefined : '3 3'}
        />
      </svg>
      <input
        className="absolute inset-0 h-full w-full cursor-pointer opacity-0"
        type="range"
        aria-label="Frame scrubber"
        min={start}
        max={end}
        step="any"
        value={Math.min(end, Math.max(start, clock.time))}
        aria-valuetext={
          active
            ? 'Pose ' + (clock.index + 1) + ' at ' + active.timestamp.toFixed(3) + ' seconds'
            : 'No nearby pose'
        }
        onChange={(event) =>
          clock.seek(locate(poses, event.target.valueAsNumber, clock.tolerance).nearest)
        }
        onKeyDown={(event) => {
          if (Number.isInteger(shortcuts[event.key])) {
            event.preventDefault();
            clock.seek(shortcuts[event.key]);
          }
        }}
      />
    </div>
  );
}

/** Keep timestamps proportional to elapsed time so unsampled intervals remain visible. */
export function PoseTimeline({
  poses,
  valid,
  clock,
}: {
  poses: Detection[];
  valid: number;
  clock: Playback;
}) {
  const pose = poses[clock.index];
  if (!poses.length)
    return (
      <p className="p-3 text-center text-sm text-token-muted">
        No valid poses. Try a clearer view or adjust the threshold.
      </p>
    );
  return (
    <section
      className="w-full max-w-3xl mx-auto shrink-0 space-y-1 px-3 py-2 text-xs text-token-text tabular-nums"
      aria-label="Pose timeline"
    >
      <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1">
        <strong>
          {pose
            ? 'Pose ' + (clock.index + 1) + ' · ' + pose.timestamp.toFixed(3) + ' s'
            : 'No pose nearby'}
        </strong>
        <span className="text-token-muted">
          {poses.length} of {valid} valid poses
        </span>
      </div>
      <ConfidenceRail poses={poses} clock={clock} />
      <div className="flex flex-wrap items-center justify-between gap-x-2 text-token-muted">
        <span>{poses[0].timestamp.toFixed(3)} s</span>
        <span>
          {pose
            ? 'Confidence ' +
              (pose.confidence * 100).toFixed(0) +
              '% · ' +
              Math.round(clock.offset * 1000) +
              ' ms'
            : 'Detection confidence'}
        </span>
        <span>{poses[poses.length - 1].timestamp.toFixed(3)} s</span>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-1">
        <div className="flex gap-1">
          <Button
            variant="secondary"
            size="sm"
            onClick={() => clock.seek(clock.previous)}
            disabled={clock.previous < 0}
            disabledReason="No earlier pose"
          >
            Prev
          </Button>
          <Button
            variant="secondary"
            size="sm"
            onClick={() => clock.seek(clock.next)}
            disabled={clock.next >= poses.length}
            disabledReason="No later pose"
          >
            Next
          </Button>
        </div>
        <label className="flex flex-wrap items-center gap-2">
          Pose tolerance
          <Select
            inputSize="sm"
            value={clock.tolerance}
            onChange={(event) => clock.setTolerance(Number(event.target.value))}
          >
            {[8, 25, 50].map((ms) => (
              <option key={ms} value={ms}>
                ±{ms} ms
              </option>
            ))}
          </Select>
        </label>
      </div>
    </section>
  );
}
