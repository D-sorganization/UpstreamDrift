import { contrast, type Group, type Marks, measure } from './tempo';

const ratio = (n: number) => (n >= 1000 || n < 0.01 ? n.toPrecision(3) : n.toFixed(2));
const portion = (n: number) => n / (n + 1);
const percent = (n: number) => (100 * n).toFixed(1) + '%';

function Split({ label, at }: { label: string; at: number }) {
  return (
    <div className="space-y-1">
      <div className="flex flex-wrap items-baseline justify-between gap-1">
        <strong>{label}</strong>
        <span>Top at {percent(at)}</span>
      </div>
      <div className="flex h-4 overflow-hidden rounded" aria-hidden="true">
        <span className="bg-teal-500" style={{ width: percent(at) }} />
        <span className="flex-1 bg-amber-500" />
      </div>
    </div>
  );
}

function Distribution({ group, at }: { group: Group; at: number }) {
  // One column per 2.5 percentage points of address-to-contact time.
  const bins = Array<number>(40).fill(0);
  for (const player of group.players) bins[Math.min(39, Math.floor(40 * portion(player.ratio)))]++;
  // Fit whole bins around the sample and reference, spanning at least 20%.
  const clipBin = Math.min(39, Math.floor(40 * at));
  const occupied = bins.map((count) => count > 0);
  const left = Math.min(clipBin, occupied.indexOf(true));
  const right = Math.max(clipBin, occupied.lastIndexOf(true));
  const width = Math.max(8, Math.min(40, right - left + 3));
  const start = Math.max(0, Math.min(40 - width, Math.floor((left + right + 1 - width) / 2)));
  const x = (fraction: number) => (400 * (fraction * 40 - start)) / width;
  const first = percent(start / 40);
  const last = percent((start + width) / 40);
  const peak = Math.max(...bins);
  const players = (n: number) => n + ' player' + (n === 1 ? '' : 's');
  return (
    <div>
      <div className="mb-1 flex flex-wrap justify-between gap-1 text-xs text-token-muted">
        <span>Time to top</span>
        <span>Peak bin · {players(peak)}</span>
      </div>
      <svg
        viewBox="0 0 400 86"
        className="w-full"
        role="img"
        aria-label={
          'Player counts by relative top time. ' +
          players(group.players.length) +
          ' from ' +
          first +
          ' to ' +
          last +
          '. The line marks this clip.'
        }
      >
        {group.middle && (
          <rect
            x={x(portion(group.middle[0]))}
            y={0}
            height={76}
            width={x(portion(group.middle[1])) - x(portion(group.middle[0]))}
            className="fill-teal-500/20"
          />
        )}
        {bins.map((count, i) =>
          count ? (
            <rect
              key={i}
              x={x(i / 40) + 1}
              y={76 - (68 * count) / peak}
              width={400 / width - 2}
              height={(68 * count) / peak}
              className="fill-teal-500"
            >
              <title>
                {i * 2.5}–{(i + 1) * 2.5}% · {players(count)}
              </title>
            </rect>
          ) : null,
        )}
        <path d="M0 76h400" stroke="currentColor" opacity=".5" />
        <path d={`M${x(at)} 0v81`} stroke="currentColor" strokeWidth={3} />
      </svg>
      <div className="flex justify-between text-xs text-token-muted">
        <span>{first}</span>
        <span>{percent((start + width / 2) / 40)}</span>
        <span>{last}</span>
      </div>
      <details className="mt-2">
        <summary className="cursor-pointer touch-target">
          Player medians · {group.players.length}
        </summary>
        <p className="max-h-24 overflow-y-auto [overflow-wrap:anywhere]">
          {group.players.map((p) => ratio(p.ratio)).join(' · ')}
        </p>
      </details>
    </div>
  );
}

const directions = {
  higher: 'The ratio stays higher under the chosen shifts.',
  lower: 'The ratio stays lower under the chosen shifts.',
  overlap: 'The ranges overlap. The direction of the difference is uncertain.',
  unavailable: 'Event windows overlap in this clip or the reference. No direction is inferred.',
};

function interval(pair: readonly [number, number] | null) {
  return pair ? ratio(pair[0]) + '–' + ratio(pair[1]) : 'Unavailable';
}

function Reference({ group, current }: { group: Group; current: ReturnType<typeof measure> }) {
  const { difference, direction } = contrast(current, group);
  return (
    <div className="space-y-3 border-t border-token-border pt-3">
      <Split label="Player median" at={portion(group.ratio)} />
      <div className="flex flex-wrap items-baseline gap-x-3">
        <strong className="text-xl" data-testid="reference-tempo">
          {ratio(group.ratio)} ∶ 1
        </strong>
        <span>
          Clip minus median {difference > 0 ? '+' : ''}
          {difference.toFixed(2)}
        </span>
      </div>
      <p>
        {group.players.length} players · {group.sources} videos · {group.clips} observations
      </p>
      <Distribution group={group} at={current.topFraction} />
      <p className="text-token-muted">
        Each bar counts players in 2.5% of the time from address to contact. The line is this clip.{' '}
        {group.middle
          ? 'Shading shows the middle half, with ratios of ' + interval(group.middle) + '.'
          : 'Four players are needed to show the middle half.'}
      </p>
      <p>Median with one-step shifts · {interval(group.range)}</p>
      <p className="font-medium">{directions[direction]}</p>
    </div>
  );
}

export function TempoChart({
  marks,
  duration,
  group,
}: {
  marks: Marks;
  duration: number;
  group: Group | null;
}) {
  const current = measure(marks, duration);
  return (
    <div className="space-y-3 rounded-xl border border-token-border bg-canvas p-4 text-sm text-token-text">
      <h3 className="text-xs font-semibold uppercase tracking-wider text-token-muted">
        Backswing / downswing
      </h3>
      <div className="text-3xl font-semibold tabular-nums" data-testid="tempo-value">
        {ratio(current.ratio)} ∶ 1
      </div>
      <Split label="Your clip" at={current.topFraction} />
      <div className="flex flex-wrap justify-between gap-1">
        <span>Back · {((marks.top - marks.address) * 1000).toFixed(1)} ms</span>
        <span>Down · {((marks.contact - marks.top) * 1000).toFixed(1)} ms</span>
      </div>
      <p>One step per mark · {interval(current.range)}</p>
      {!current.range && <p>Adjacent event windows touch or overlap.</p>}
      {group && <Reference group={group} current={current} />}
      <p className="text-xs text-token-muted">
        Times use the file clock. Bars run from address to contact. Each mark may move independently
        by one step. The range describes sensitivity to marking.
      </p>
    </div>
  );
}
