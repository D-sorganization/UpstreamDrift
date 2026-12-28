import { useMemo, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { Input } from '@/components/ui/Input';
import { receipt } from './receipt';
import { saveBlob } from '@/utils/saveBlob';
import { bounds, inspect, plot, type Row, type Group } from './window';
import { WindowPlot } from './WindowPlot';

interface Props {
  records: Row[];
  numeric: string[];
  groups: string[];
  treated: boolean;
}
const blank = ['', '', '', ''];
const fields = ['X minimum', 'X maximum', 'Y minimum', 'Y maximum'];

function Selector({
  name,
  value,
  options,
  change,
}: {
  name: string;
  value: string;
  options: string[];
  change: (choice: string) => void;
}) {
  return (
    <label className="grid min-w-0 gap-1">
      {name}
      <Select
        aria-label={name}
        inputSize="sm"
        className="w-full min-w-0"
        value={value}
        onChange={(e) => change(e.target.value)}
      >
        {options.map((k) => (
          <option key={k} value={k}>
            {k || 'All rows'}
          </option>
        ))}
      </Select>
    </label>
  );
}

function Results({
  records,
  axes,
  group,
  treated,
  limits,
  central,
}: Pick<Props, 'records' | 'treated'> & {
  axes: [string, string];
  group: Group | null;
  limits: string[];
  central: boolean;
}) {
  const result = useMemo(() => {
    try {
      const target = bounds(limits);
      const study = inspect(records, axes, group, target);
      const layout = study.points.length ? plot(study.points, central) : null;
      return { study, layout, target };
    } catch (e) {
      return { error: e instanceof Error ? e.message : 'Invalid selection.' };
    }
  }, [records, axes, group, limits, central]);
  const { study, layout, target } = result;
  const source = treated ? 'Treated' : 'Original';
  const [failure, report] = useState(false);
  const save = async () => {
    if (!study || !layout) return;
    report(false);
    try {
      const audit = await receipt(records, study, { source, axes, group, target, central }, layout);
      saveBlob(
        new Blob([JSON.stringify(audit, null, 2)], { type: 'application/json' }),
        'coaching-window.json',
      );
    } catch {
      report(true);
    }
  };
  return (
    <div className="min-w-0 space-y-3">
      {study ? (
        <div className="flex flex-wrap justify-between gap-2">
          <span>
            {source} · {study.points.length} {study.points.length === 1 ? 'pair' : 'pairs'} ·{' '}
            {study.skipped.length} skipped
          </span>
          {study.hits !== null && (
            <strong>
              {study.hits} of {study.points.length} inside ·{' '}
              {((100 * study.hits) / study.points.length).toFixed(1)}%
            </strong>
          )}
        </div>
      ) : (
        <p role="alert">{result.error}</p>
      )}
      {layout && study ? (
        <>
          <div className="flex flex-wrap justify-between gap-2 break-all text-xs">
            <span>X · {axes[0]}</span>
            <span>Y · {axes[1]}</span>
          </div>
          <WindowPlot layout={layout} points={study.points} limits={target} />
        </>
      ) : (
        study && <p>No finite shot pairs in this group.</p>
      )}
      {study && study.skipped.length > 0 && (
        <details>
          <summary className="cursor-pointer">Skipped rows ({study.skipped.length})</summary>
          <ul className="max-h-36 overflow-auto">
            {study.skipped.map((r) => (
              <li key={r.row}>
                Row {r.row} · {r.reason}
              </li>
            ))}
          </ul>
        </details>
      )}
      <Button
        size="sm"
        variant="secondary"
        disabled={!layout}
        disabledReason="Select a valid window with at least one pair"
        onClick={save}
      >
        Save window JSON
      </Button>
      {failure && (
        <p role="alert">
          Could not save the receipt. Use a secure browser context with Web Crypto and allow
          downloads.
        </p>
      )}
    </div>
  );
}

function Study({ records, numeric, groups, treated }: Props) {
  const [axes, choose] = useState<[string, string]>([numeric[0], numeric[1]]);
  const [field, setField] = useState('');
  const [pick, setPick] = useState('');
  const [limits, setLimits] = useState(blank);
  const [central, zoom] = useState(false);
  const choices = useMemo(() => {
    const unique = new Map<string, Group>();
    if (!field) return unique;
    const values = new Set(records.map((r) => r[field] ?? null));
    for (const value of values) {
      let key =
        typeof value === 'string' ? value : value === null ? '(missing)' : value + ' (number)';
      while (!key || unique.has(key)) key += ' (' + typeof value + ')';
      unique.set(key, { field, value });
    }
    return unique;
  }, [field, records]);
  const index = pick || choices.keys().next().value || '';
  return (
    <div className="grid min-w-0 gap-4 pt-3 text-sm xl:grid-cols-[minmax(14rem,1fr)_minmax(0,2fr)]">
      <div className="grid min-w-0 content-start gap-3">
        {['Horizontal', 'Vertical'].map((label, i) => (
          <Selector
            key={label}
            name={label}
            options={numeric}
            value={axes[i]}
            change={(k) => {
              choose(i ? [axes[0], k] : [k, axes[1]]);
              setLimits(blank);
            }}
          />
        ))}
        <Selector
          name="Separate by"
          options={['', ...groups.filter(Boolean)]}
          value={field}
          change={(k) => {
            setField(k);
            setPick('');
          }}
        />
        {field && (
          <Selector name="Group" options={[...choices.keys()]} value={index} change={setPick} />
        )}
        <p className="text-xs text-token-muted">
          Use the column units. Bounds include both endpoints. Leave all four blank to explore.
        </p>
        <div className="grid grid-cols-2 gap-2">
          {fields.map((name, i) => (
            <label key={name} className="grid gap-1 text-xs">
              {name}
              <Input
                inputSize="sm"
                className="min-w-0 w-full"
                type="number"
                step="any"
                value={limits[i]}
                onChange={(e) => setLimits(limits.map((v, j) => (i === j ? e.target.value : v)))}
              />
            </label>
          ))}
        </div>
        <Button size="sm" variant="secondary" onClick={() => setLimits(blank)}>
          Clear limits
        </Button>
        <label>
          <input type="checkbox" checked={central} onChange={(e) => zoom(e.target.checked)} />{' '}
          Central 90% per axis
        </label>
        <p className="text-xs text-token-muted">
          Uses percentiles 5–95 with at least 20 pairs. Diamonds mark off-scale rows. Zoom preserves
          counts.
        </p>
      </div>
      <Results
        records={records}
        axes={axes}
        group={choices.get(index) ?? null}
        limits={limits}
        central={central}
        treated={treated}
      />
    </div>
  );
}

export function ShotWindow(props: Props) {
  const [active, activate] = useState(false);
  const [table, reset] = useState({ rows: props.records, id: 0 });
  if (table.rows !== props.records) reset({ rows: props.records, id: table.id + 1 });
  if (props.numeric.length < 2) return null;
  return (
    <details
      className="min-w-0 rounded-lg border border-(--sidekick-color-border) bg-(--sidekick-color-surface) p-4 text-(--sidekick-color-text)"
      onToggle={(e) => {
        if (e.currentTarget.open) activate(true);
      }}
    >
      <summary className="cursor-pointer font-semibold">Coaching Window</summary>
      <p className="mt-2 text-xs text-token-muted">
        One row per attempt. Choose comparable conditions first. Row numbers refer to the active
        table before grouping. Select a mark or use the slider.
      </p>
      {active && <Study key={table.id} {...props} />}
    </details>
  );
}
