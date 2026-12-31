import { useRef, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { saveBlob } from '@/utils/saveBlob';
import type { Clip } from '../traceSamples';
import { EventGraphic } from './EventGraphic';
import { eventSheet, MAX_EVENTS, type Sheet } from './model';

type Props = { a: Clip; b: Clip; events: string[]; anchor: string; channel: string };

function Readings({ sheet }: { sheet: Sheet }) {
  return (
    <div className="space-y-2 tabular-nums lg:sr-only">
      <p>{sheet.label} · {sheet.unit === '1' ? 'Unitless' : sheet.unit} · Time from {sheet.anchor}</p>
      {sheet.rows.map(({ event, a, b, difference }) => (
        <div className="space-y-1 rounded border border-token-border p-3" key={event}>
          <strong>{event}</strong>
          {[a, b].map(({ value, ms }, i) => (
            <p className="flex flex-wrap justify-between gap-x-3" key={i}>
              <span>{i ? '◆ B · Player' : '● A · Reference'}</span>
              <span>{value ?? 'Gap'} · {Number(ms.toPrecision(5))} ms</span>
            </p>
          ))}
          <p className="flex flex-wrap justify-between gap-x-3">
            <span>B − A</span><b>{difference === null ? '—' : Number(difference.toPrecision(5))}</b>
          </p>
        </div>
      ))}
    </div>
  );
}

function Builder({ a, b, channel, events, anchor }: Props) {
  const [selected, set] = useState([anchor]);
  const drawing = useRef<SVGSVGElement>(null);
  const sheet = selected.length ? eventSheet(a, b, anchor, channel, selected) : null;

  function save(format: 'svg' | 'json') {
    if (!sheet || !drawing.current) return;
    const file = format === 'svg'
      ? new Blob([new XMLSerializer().serializeToString(drawing.current)], { type: 'image/svg+xml' })
      : new Blob([JSON.stringify(sheet, null, 2)], { type: 'application/json' });
    saveBlob(file, 'swing-events.' + format);
  }

  return (
    <section className="mt-2 min-w-0 space-y-3" aria-label="Build Event Sheet">
      <p>Choose up to ten events. Compare the same scalar at each recording’s own marked sample.
        Use the Align At control above to change the origin of both clocks.</p>
      <fieldset>
        <legend className="font-semibold">{selected.length} of {MAX_EVENTS} selected</legend>
        <div className="flex max-h-48 flex-wrap gap-x-4 overflow-y-auto">
          {events.map((event) => {
            const included = selected.includes(event);
            return (
              <label key={event} className="flex min-h-11 min-w-0 items-center gap-2">
                <input type="checkbox" aria-label={'Include ' + event} checked={included}
                  disabled={!included && selected.length === MAX_EVENTS}
                  onChange={() => set(included
                    ? selected.filter((item) => item !== event) : [...selected, event])} />
                <span>{event}</span>
              </label>
            );
          })}
        </div>
      </fieldset>
      {sheet && <>
        <div className="sidekick-focus-ring overflow-x-auto rounded" tabIndex={0}
          role="region" aria-label="Printable Event Preview">
          <div className="min-w-[820px]"><EventGraphic ref={drawing} sheet={sheet} /></div>
        </div>
        <Readings sheet={sheet} />
      </>}
      <p className="text-xs">Check labels for personal details before sharing. SVG shortens long labels
        and rounds to five significant digits. JSON includes the full definitions and values.
        Differences use ordinary subtraction. Avoid wrapped angles.</p>
      <div className="flex flex-wrap gap-2">
        <Button variant="secondary" disabled={!sheet} onClick={() => save('svg')}>Save Event SVG</Button>
        <Button variant="secondary" disabled={!sheet} onClick={() => save('json')}>Save Event JSON</Button>
      </div>
    </section>
  );
}

/** The containing comparison is keyed by both files and resets this selection on replacement. */
export function EventSheet(props: Props) {
  const [open, toggle] = useState(false);
  return (
    <div className="min-w-0">
      <Button variant="secondary" aria-expanded={open} onClick={() => toggle(!open)}>Event Sheet</Button>
      {open && <Builder {...props} />}
    </div>
  );
}
