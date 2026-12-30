import { useRef } from 'react';
import { Button } from '@/components/ui/Button';
import { Input } from '@/components/ui/Input';
import { saveBlob } from '@/utils/saveBlob';
import {
  MAX_BYTES,
  domain,
  rangeStats,
  readLayout,
  validLimits,
  writeLayout,
  type Axis,
  type Plot,
  type Layout,
} from './layout';

interface Props {
  plot: Plot;
  layout: Layout;
  busy: boolean;
  apply: (layout: Layout) => void;
  run: (task: () => Promise<void>) => Promise<void>;
}

function UnitSettings({
  unit,
  plot,
  layout,
  apply,
}: Pick<Props, 'plot' | 'layout' | 'apply'> & { unit: string }) {
  const axis = layout.axes.find((a) => a.unit === unit);
  const remaining = layout.axes.filter((a) => a.unit !== unit);
  const bounds = domain(layout, unit);
  function override(next?: Axis) {
    apply({ ...layout, axes: next ? [...remaining, next] : remaining });
  }
  return (
    <section
      aria-label={'Scale for ' + unit}
      className="min-w-0 space-y-2 rounded-lg bg-canvas p-3"
    >
      <label className="flex min-h-11 items-center gap-2 text-sm font-medium">
        <input
          type="checkbox"
          checked={!!axis}
          onChange={(e) => override(e.target.checked ? { unit, min: '', max: '' } : undefined)}
        />
        Separate scale for {unit}
      </label>
      {axis && (
        <>
          <div className="grid grid-cols-2 gap-2">
            {(['min', 'max'] as const).map((key) => {
              const name = key === 'min' ? 'Minimum' : 'Maximum';
              return (
                <label className="text-xs text-token-muted" key={key}>
                  {name}
                  <Input
                    className="mt-1 w-full"
                    type="text"
                    inputMode="decimal"
                    placeholder="Auto"
                    aria-label={name + ' for ' + unit}
                    value={axis[key]}
                    onChange={(e) => override({ ...axis, [key]: e.target.value })}
                  />
                </label>
              );
            })}
          </div>
          {!validLimits(axis) && (
            <p role="alert" className="text-sm">
              Use finite limits with minimum below maximum. Showing the automatic scale.
            </p>
          )}
        </>
      )}
      <dl className="space-y-2 text-xs">
        {layout.selected
          .filter((k) => plot.channels[k].unit === unit)
          .map((k) => {
            const { missing, clipped, total } = rangeStats(plot.channels[k].values, bounds);
            return (
              <div key={k} className="flex flex-wrap items-baseline justify-between gap-1">
                <dt className="wrap-anywhere">{k}</dt>
                <dd title={total + ' samples'} className="tabular-nums text-token-muted">
                  {missing} missing · {clipped} clipped
                </dd>
              </div>
            );
          })}
      </dl>
    </section>
  );
}

/** Save display metadata only. Validate the entire template before applying it. */
export function PlotLayoutPanel({ plot, layout, apply, busy, run }: Props) {
  const file = useRef<HTMLInputElement>(null);
  const units = new Set(layout.selected.map((k) => plot.channels[k].unit));
  const missingMetadata = !plot.provenance?.world_frame || !plot.provenance?.convention;
  async function save() {
    const content = writeLayout(plot, layout);
    saveBlob(new Blob([content], { type: 'application/json' }), 'biomechanics-layout.json');
  }
  async function load(source: File) {
    if (source.size > MAX_BYTES) throw new Error('Choose a layout no larger than 256 KiB.');
    let doc: unknown;
    const text = await source.text();
    try {
      doc = JSON.parse(text);
    } catch {
      throw new Error('Choose a valid JSON plot layout.');
    }
    apply(readLayout(doc, plot));
  }
  return (
    <details className="rounded-lg border border-token-border bg-surface p-3 text-token-text">
      <summary className="cursor-pointer font-medium">Coaching layout</summary>
      <fieldset disabled={busy} className="mt-2 min-w-0 space-y-3">
        <p className="text-sm text-token-muted">
          Choose a scale for each unit or use the common Y limits. Clipped samples stay in the data
          export.
        </p>
        <div className="flex flex-wrap items-center gap-2">
          <Button
            size="sm"
            disabled={missingMetadata || !layout.selected.length}
            disabledReason="Select channels with a known coordinate convention."
            onClick={() => void run(save)}
          >
            Save layout
          </Button>
          <Button
            size="sm"
            variant="secondary"
            disabled={missingMetadata}
            disabledReason="A known coordinate convention is required."
            onClick={() => file.current?.click()}
          >
            Load layout
          </Button>
          <input
            type="file"
            accept=".json,application/json"
            ref={file}
            hidden
            aria-label="Load plot layout"
            onChange={(event) => {
              const source = event.target.files?.[0];
              event.target.value = '';
              if (source) void run(() => load(source));
            }}
          />
          <Button
            size="sm"
            variant="secondary"
            onClick={() => apply({ ...layout, min: '', max: '', axes: [] })}
          >
            Reset scales
          </Button>
        </div>
        <p className="text-xs text-token-muted">
          {missingMetadata
            ? 'This result lacks a world frame or convention. Choose scales manually.'
            : 'Layouts save channel names, definitions, frames, units, colors, scales and event visibility. Load on a compatible trial using the same angle units.'}
        </p>
        <div className="grid gap-3 sm:grid-cols-2">
          {[...units].map((unit) => (
            <UnitSettings key={unit} unit={unit} plot={plot} layout={layout} apply={apply} />
          ))}
        </div>
      </fieldset>
    </details>
  );
}
