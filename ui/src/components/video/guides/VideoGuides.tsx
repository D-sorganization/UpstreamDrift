import { useEffect, useRef, useState, type ReactNode, type RefObject } from 'react';
import { LineComparison } from './lengths/LineComparison';
import { imagePoint, span, stepCursor, type Point, type Size } from './geometry';
import { LineMotion } from './strip/LineMotion';
import { GuideLayer } from './GuideLayer';
import { description, TOOLS, type Mark, type Tool } from './marks';

const COLOURS = { Amber: '#ffcc33', Aqua: '#38f4da', White: '#ffffff', Rose: '#ff7097' };
const CONTROL =
  'sidekick-focus-ring min-h-11 rounded border border-token-border bg-surface px-3 text-sm text-token-text';
const STEPS = {
  Angle: ['First endpoint', 'Vertex', 'Second endpoint'],
  Circle: ['Center', 'Point on the rim'],
  Line: ['First endpoint', 'Second endpoint'],
};

interface Props {
  videoRef: RefObject<HTMLVideoElement | null>;
  image: Size | null;
  children: (drawing: boolean) => ReactNode;
}

/** Key this component by clip. Guides are local to a single source pixel grid. */
export function VideoGuides({ videoRef, image, children }: Props) {
  const grid = image ? image.width + 'x' + image.height : null;
  const [previousGrid, rememberGrid] = useState(grid);
  const [marks, setMarks] = useState<Mark[]>([]);
  const [visible, show] = useState(true);
  const [colour, choose] = useState<string>(COLOURS.Amber);
  const [pending, setPending] = useState<Mark | null>(null);
  const [cursor, move] = useState<Point>([0, 0]);
  const [error, warn] = useState('');
  const surface = useRef<HTMLButtonElement>(null);
  const opener = useRef<HTMLButtonElement | null>(null);
  const drawing = pending !== null;

  // Revoke the old pixel coordinates before rendering a changed resolution.
  if (previousGrid !== grid) {
    rememberGrid(grid);
    setMarks([]);
    setPending(null);
    warn('');
  }
  useEffect(() => {
    if (drawing) surface.current?.focus();
    else opener.current?.focus({ preventScroll: true });
  }, [drawing]);

  function begin(tool: Tool, button: HTMLButtonElement) {
    if (!image) return;
    videoRef.current?.pause();
    opener.current = button;
    warn('');
    show(true);
    move([image.width / 2, image.height / 2]);
    setPending({ tool, colour, points: [] });
  }
  function place(point: Point | null) {
    if (!pending) return;
    if (!point) return warn('Choose a point inside the video.');
    const previous = pending.points[pending.points.length - 1];
    if (previous && span(previous, point) < 1)
      return warn('Choose a distinct point at least one pixel away.');
    const next = { ...pending, points: [...pending.points, point] };
    warn('');
    move(point);
    if (next.points.length === STEPS[next.tool].length) {
      setMarks((old) => [...old, next]);
      setPending(null);
    } else setPending(next);
  }
  function cancel() {
    warn('');
    setPending(null);
  }

  return (
    <div className="max-h-full w-full max-w-3xl overflow-y-auto">
      <div
        className="relative w-full max-h-[56vh]"
        style={{ aspectRatio: image ? image.width / image.height : 16 / 9 }}
        data-testid="video-overlay-container"
      >
        {children(drawing)}
        {image && visible && (drawing || marks.length > 0) && (
          <GuideLayer image={image} marks={marks} pending={pending} cursor={cursor} />
        )}
        {image && pending && (
          <button
            type="button"
            ref={surface}
            className="sidekick-focus-ring absolute inset-0 h-full w-full cursor-crosshair touch-manipulation"
            aria-label={`Place point · ${STEPS[pending.tool][pending.points.length]}`}
            onPointerMove={(e) => {
              if (e.pointerType === 'touch') return;
              const point = imagePoint(e.currentTarget.getBoundingClientRect(), image, [
                e.clientX,
                e.clientY,
              ]);
              if (point) move(point);
            }}
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                e.preventDefault();
                cancel();
              } else if (e.key.startsWith('Arrow')) {
                e.preventDefault();
                move((old) => stepCursor(old, e.key, image, e.shiftKey));
              }
            }}
            onClick={(e) =>
              place(
                e.detail === 0
                  ? cursor
                  : imagePoint(e.currentTarget.getBoundingClientRect(), image, [e.clientX, e.clientY]),
              )
            }
          />
        )}
      </div>
      {image && (
        <section
          aria-label="Video guides"
          className="mt-2 space-y-2 rounded-lg bg-canvas p-2 text-sm text-token-text"
        >
          <div className="flex flex-wrap items-center gap-2">
            {TOOLS.map((tool) => (
              <button
                key={tool}
                type="button"
                disabled={drawing}
                className={CONTROL}
                onClick={(e) => begin(tool, e.currentTarget)}
              >
                {tool}
              </button>
            ))}
            {pending ? (
              <button type="button" className={CONTROL} onClick={cancel}>
                Cancel
              </button>
            ) : (
              <>
                <select
                  className={CONTROL}
                  aria-label="Guide Color"
                  value={colour}
                  onChange={(e) => choose(e.target.value)}
                >
                  {Object.entries(COLOURS).map(([name, c]) => (
                    <option key={c} value={c}>
                      {name}
                    </option>
                  ))}
                </select>
                {marks.length > 0 && (
                  <>
                    <button type="button" className={CONTROL} onClick={() => show(!visible)}>
                      {visible ? 'Hide Guides' : 'Show Guides'}
                    </button>
                    <button
                      type="button"
                      className={CONTROL}
                      onClick={() => setMarks((m) => m.slice(0, -1))}
                    >
                      Undo
                    </button>
                  </>
                )}
              </>
            )}
          </div>
          {pending && (
            <p role="status">
              {error || STEPS[pending.tool][pending.points.length]} · Tap the image or use arrows and
              Enter. Shift moves one pixel. Escape cancels.
            </p>
          )}
          {marks.length > 0 && visible && (
            <>
              <p>Image plane only · Guides stay in place during playback.</p>
              <ol className="flex flex-wrap gap-x-4 gap-y-1 tabular-nums">
                {marks.map((mark, i) => (
                  <li key={i}>
                    <span
                      aria-hidden="true"
                      className="mr-1 inline-block h-3 w-3 rounded-full border border-token-border"
                      style={{ backgroundColor: mark.colour }}
                    />
                    {i + 1}. {description(mark)}
                  </li>
                ))}
              </ol>
              {!drawing && <LineMotion key={marks.length} videoRef={videoRef} image={image} marks={marks} />}
            </>
          )}
          {visible && !drawing && marks.length >= 2 && (
            <LineComparison key={marks.length} marks={marks} />
          )}
        </section>
      )}
    </div>
  );
}
