import { useState, type KeyboardEvent } from 'react';
import { Button } from '@/components/ui/Button';
import { baseline, locate, MIN_SPAN, repeatsAnchor, type Marks, type Point } from './alignment';

export type Still = {
  width: number;
  height: number;
  url: string;
  time: number;
  marks: Marks;
};

const label = ['Anchor 1', 'Anchor 2', 'Check'];
const clamp = (x: number, max: number) => Math.min(max, Math.max(0, x));

export function LandmarkPicker({
  side,
  still,
  onUpdate,
}: {
  side: string;
  still: Still;
  onUpdate: (next: Still) => void;
}) {
  const { width, height, marks } = still;
  const [index, select] = useState(0);
  const [cursor, move] = useState({ x: width / 2, y: height / 2 });
  const span = baseline(marks);
  const complete = marks.filter(Boolean).length === 3;
  const percent = ({ x, y }: Point) => ({
    left: (x / width) * 100 + '%',
    top: (y / height) * 100 + '%',
  });

  function place(p: Point) {
    const next = [...marks];
    next[index] = p;
    onUpdate({ ...still, marks: next });
    const advance = [0, 1, 2].find((i) => !next[i]);
    select(advance ?? index);
    move(p);
  }

  function nudge(event: KeyboardEvent) {
    const step = event.shiftKey ? 1 : 8;
    const dx = Number(event.key === 'ArrowRight') - Number(event.key === 'ArrowLeft');
    const dy = Number(event.key === 'ArrowDown') - Number(event.key === 'ArrowUp');
    if (dx || dy) {
      event.preventDefault();
      move((p) => ({ x: clamp(p.x + dx * step, width), y: clamp(p.y + dy * step, height) }));
    }
  }

  return (
    <>
      <div className="flex flex-wrap gap-1">
        {label.map((name, i) => (
          <Button
            key={name}
            size="sm"
            aria-label={side + ' ' + name}
            aria-pressed={index === i}
            variant={index === i ? 'primary' : 'secondary'}
            onClick={() => {
              select(i);
              move(marks[i] ?? cursor);
            }}
          >
            {marks[i] && <span aria-hidden="true">✓&nbsp;</span>}
            {name}
          </Button>
        ))}
      </div>
      <Button
        aria-label={'Place Landmarks ' + side}
        variant="ghost"
        onKeyDown={nudge}
        className="group relative mx-auto block w-full cursor-crosshair overflow-hidden"
        style={{ display: 'block', padding: 0, maxWidth: (50 * width) / height + 'dvh' }}
        onClick={(event) => {
          const p = event.detail
            ? locate(
                event.currentTarget.getBoundingClientRect(),
                still,
                event.clientX,
                event.clientY,
              )
            : cursor;
          if (p) place(p);
        }}
      >
        <img alt="" src={still.url} className="block w-full" draggable={false} />
        {marks.map(
          (p, i) =>
            p && (
              <span
                key={i}
                style={percent(p)}
                className="absolute size-5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white bg-black/70 text-xs font-bold text-white"
              >
                {i === 2 ? 'C' : i + 1}
              </span>
            ),
        )}
        <span
          aria-hidden="true"
          style={percent(cursor)}
          className="absolute hidden size-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white ring-2 ring-black group-focus-visible:block"
        />
      </Button>
      <p className="text-xs tabular-nums text-token-muted" role="status">
        {complete ? 'Edit ' : 'Place '}
        {label[index]} · x {cursor.x.toFixed(1)} · y {cursor.y.toFixed(1)} px
      </p>
      {span !== null && span < MIN_SPAN ? (
        <p role="alert">
          Place the anchors at least {MIN_SPAN} px apart. Use widely separated points.
        </p>
      ) : (
        repeatsAnchor(marks) && (
          <p role="alert">Choose a different check point, separate from both anchors.</p>
        )
      )}
    </>
  );
}
