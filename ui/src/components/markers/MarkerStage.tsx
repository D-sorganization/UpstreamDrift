import { Fragment, useState, type ReactNode } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import type { SkeletonJointData } from '@/utils/skeletonJoints';
import { focus, hues, scene, type Plane, type Focus } from './scene';

type Frame = ReturnType<typeof scene>;
type Render = (frame: Frame & { fit: Focus | null; labels: boolean }) => ReactNode;

/** Lock the initial fit, even if an observation disappears during playback. */
function Framed({
  joints,
  source,
  frame,
  original,
  labels,
  children,
}: {
  joints: SkeletonJointData[];
  source?: string | null;
  frame: Frame;
  original: boolean;
  labels: boolean;
  children: Render;
}) {
  // A recording selection may precede its first sample. Hold the last
  // pose until the observation array changes, then acquire the new fit.
  const [lock, setLock] = useState(() => ({ source, joints, fit: focus(frame.points) }));
  if (lock.joints !== joints || (!lock.fit && frame.points.length)) {
    setLock({
      source,
      joints,
      fit: lock.source === source && lock.fit ? lock.fit : focus(frame.points),
    });
    return null;
  }
  return (
    <Fragment key={lock.source}>
      {children({ ...frame, fit: original ? null : lock.fit, labels })}
    </Fragment>
  );
}

export function MarkerStage({
  joints,
  source,
  children,
}: {
  source?: string | null;
  joints: SkeletonJointData[];
  children: Render;
}) {
  const [plane, setPlane] = useState<Plane>('xy');
  const [threshold, setThreshold] = useState(0);
  const [original, setOriginal] = useState(false);
  const [body, setBody] = useState(false);
  const [reset, refit] = useState(0);
  const [labels, setLabels] = useState(true);
  const frame = scene(joints, plane, threshold / 100, body);
  const shown = frame.points.length;
  return (
    <>
      <Framed
        source={source}
        joints={joints}
        key={[plane, frame.linked, original, reset].join('/')}
        frame={frame}
        original={original}
        labels={labels}
      >
        {children}
      </Framed>
      {joints.length > 0 && (
        <details className="absolute bottom-12 sm:bottom-2 left-1/2 z-10 max-h-[75%] w-[min(20rem,94%)] -translate-x-1/2 overflow-auto rounded-lg border border-(--sidekick-color-border) bg-(--sidekick-color-surface) p-2 text-xs text-(--sidekick-color-text) shadow-lg">
          <summary className="cursor-pointer px-1 py-1">
            <strong>View settings</strong>
            <span className="float-right tabular-nums">
              {shown} of {joints.length} shown
            </span>
          </summary>
          <div className="grid gap-3 px-1 py-2">
            <div className="flex items-center justify-between gap-2">
              <label>
                Axes{' '}
                <Select
                  inputSize="sm"
                  value={plane}
                  onChange={(e) => setPlane(e.target.value as Plane)}
                >
                  <option value="xy">X · Y up</option>
                  <option value="zy">Z · Y up</option>
                  <option value="xz">X · Z up</option>
                </Select>
              </label>
              <Button
                size="sm"
                variant="secondary"
                disabled={!shown}
                disabledReason="No visible markers to fit"
                onClick={() => {
                  setOriginal(false);
                  refit((n) => n + 1);
                }}
              >
                Fit frame
              </Button>
            </div>
            <label>
              Minimum confidence <span className="float-right tabular-nums">{threshold}%</span>
              <input
                aria-label="Minimum confidence"
                type="range"
                className="block w-full"
                min={0}
                max={100}
                value={threshold}
                onChange={(e) => setThreshold(e.target.valueAsNumber)}
              />
            </label>
            <div className="flex flex-wrap justify-between gap-2">
              <label>
                <input
                  type="checkbox"
                  checked={original}
                  onChange={(e) => setOriginal(e.target.checked)}
                />{' '}
                Original framing
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={labels}
                  onChange={(e) => setLabels(e.target.checked)}
                />{' '}
                2D labels
              </label>
            </div>
            {frame.available && (
              <label>
                <input
                  type="checkbox"
                  checked={frame.linked}
                  onChange={(e) => setBody(e.target.checked)}
                />{' '}
                Body markers only
              </label>
            )}
            {frame.linked && (
              <p>
                <span style={{ color: hues.left }}>● Left</span> ·{' '}
                <span style={{ color: hues.right }}>● Right</span> · Links join observed markers
              </p>
            )}
            <p className="text-token-muted">
              Missing markers stay hidden. Fit holds until you reframe or change axes or layout.
            </p>
          </div>
        </details>
      )}
    </>
  );
}
