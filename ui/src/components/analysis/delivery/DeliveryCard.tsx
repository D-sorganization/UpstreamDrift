import { useState, type ReactNode } from 'react';
import { Button } from '@/components/ui/Button';
import { DirectionPlot } from './DirectionPlot';
import { bearing, directions, type Delivery } from './reference';

const eventName = {
  explicit: 'Selected sample',
  last_pre_contact: 'Last sample before contact',
  peak_clubhead_speed: 'Peak speed estimate · contact unconfirmed',
};
const handName = { left: 'Left-handed', right: 'Right-handed' };
const degrees = (n: number | null) => (n === null ? '—' : Number(n.toFixed(3)) + '°');

function manual(angle: number | null) {
  if (angle === null) return '—';
  if (Math.abs(angle) > 89) return 'Outside manual range';
  return degrees(angle);
}

function Guide({ card }: { card: Delivery }) {
  const [aim, setAim] = useState(0);
  const display = directions(card, aim);
  const canAim = display.path !== null || display.face !== null;
  return (
    <div className="space-y-4 px-4 pb-5 text-sm">
      <div>
        <p className="text-token-muted">
          {card.event ? eventName[card.event] : 'Unknown sample source'}
        </p>
        <p className="mt-1 text-lg font-semibold">
          {card.speed === null ? 'Speed unavailable' : card.speed + ' ' + card.unit}
        </p>
        <p>
          {card.hand ? handName[card.hand] : 'Handedness unknown'} · Target heading{' '}
          {degrees(card.heading)}
        </p>
      </div>
      <div className="grid grid-cols-2 gap-4 rounded-xl border border-token-border bg-surface p-3">
        <DirectionPlot view="overhead" travel={display.path} normal={display.face} />
        <DirectionPlot view="vertical" travel={card.attack} normal={card.loft} />
      </div>
      <div className="grid grid-cols-2 gap-4 text-xs text-token-muted">
        <div>
          Face relative to path
          <strong className="block text-sm text-token-text">
            {bearing(display.relative, 'overhead')}
          </strong>
        </div>
        <div>
          3D spin loft<strong className="block text-sm text-token-text">{degrees(card.spin)}</strong>
        </div>
      </div>
      <div className="border-y border-token-border py-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span>{aim === 0 ? 'Original aim' : 'Aim ' + bearing(aim, 'overhead')}</span>
          <Button
            size="sm"
            variant="secondary"
            className="min-h-10"
            onClick={() => setAim(0)}
            disabled={aim === 0}
          >
            Reset aim
          </Button>
        </div>
        <input
          type="range"
          className="block h-11 w-full accent-[var(--sidekick-color-info)]"
          aria-label="Aim shift"
          aria-valuetext={bearing(aim, 'overhead')}
          min={-10}
          max={10}
          step={0.5}
          value={aim}
          disabled={!canAim}
          onChange={(e) => setAim(e.currentTarget.valueAsNumber)}
        />
        <p className="text-xs text-token-muted">
          {canAim
            ? 'Shift the aim up to 10° either way. The swing stays fixed. Face relative to path and spin loft stay the same.'
            : 'Lateral directions require a known hand and a reported path or face angle.'}
        </p>
      </div>
      <div className="space-y-2">
        <h3 className="font-semibold">Manual delivery {aim !== 0 ? '· shifted aim' : ''}</h3>
        <p className="text-xs text-token-muted">
          Reference only. No simulator settings were changed. Positive means right of target or
          upward.
        </p>
        <dl className="space-y-1 tabular-nums">
          <div className="flex flex-wrap justify-between gap-1">
            <dt>Manual Club Path</dt>
            <dd>{manual(display.path)}</dd>
          </div>
          <div className="flex flex-wrap justify-between gap-1">
            <dt>Manual Attack Angle</dt>
            <dd>{manual(card.attack)}</dd>
          </div>
        </dl>
        <p className="text-xs text-token-muted">
          Check the tracked point before copying values. The card uses the face center. Shaft lean
          cannot be inferred from loft alone.
        </p>
      </div>
      <details className="text-xs">
        <summary className="cursor-pointer py-3 font-medium">Original angles and signs</summary>
        <p>
          Path {degrees(card.path)} · Face {degrees(card.face)} · Face to path{' '}
          {degrees(card.relative)}
        </p>
        <p className="mt-2 text-token-muted">
          The source uses positive for in-to-out path and open face. Left-handed readings reverse
          sign in the overhead view. Angles use true scale. Line lengths distinguish the directions.
          A dash marks unavailable data.
        </p>
      </details>
    </div>
  );
}

/** Keep the simulator mounted through aim edits and panel visibility changes. */
export function DeliveryCard({ card, children }: { card: Delivery; children: ReactNode }) {
  const [open, toggle] = useState(true);
  return (
    <div
      className={
        'flex h-dvh min-w-0 flex-col overflow-hidden bg-canvas text-token-text ' +
        (open ? 'lg:flex-row' : '')
      }
    >
      <section
        aria-label="Delivery reference"
        className={
          'flex min-h-0 shrink-0 flex-col border-token-border ' +
          (open ? 'max-h-[48dvh] border-b lg:max-h-none lg:w-[350px] lg:border-r' : '')
        }
      >
        <header className="flex flex-wrap items-center justify-between gap-1 px-4 py-2">
          <h2 className="font-semibold">Delivery reference</h2>
          <Button
            size="sm"
            variant="secondary"
            className="min-h-11"
            aria-expanded={open}
            onClick={() => toggle(!open)}
          >
            {open ? 'Hide reference' : 'Show reference'}
          </Button>
        </header>
        <div hidden={!open} className="min-h-0 overflow-y-auto overscroll-contain">
          <Guide card={card} />
        </div>
      </section>
      <div className="min-h-0 min-w-0 flex-1 overflow-auto">{children}</div>
    </div>
  );
}
