import { Button } from '@/components/ui/Button';
import { useRef, useState } from 'react';
import { Input } from '@/components/ui/Input';
import { Select } from '@/components/ui/Select';
import type { Mark } from '../marks';
import {
  compareLengths,
  decimal,
  lineLengths,
  type GuideLength,
  type Estimate,
} from './comparison';

const rounded = (n: number, places: number) =>
  String(Number(n > 0 && n < 10 ** -places ? n.toPrecision(2) : n.toFixed(places)));

function ordering({ low, high }: Estimate) {
  if (high < 100) return 'Shorter throughout the range';
  if (low > 100) return 'Longer throughout the range';
  return 'Equal lengths possible';
}

function percentLabel(n: number) {
  // A rounded 100% must never contradict the ordering next to it.
  if (n !== 100 && rounded(n, 1) === '100') {
    const precise = rounded(n, 3);
    return precise === '100' ? (n < 100 ? 'below 100%' : 'above 100%') : precise + '%';
  }
  return rounded(n, 1) + '%';
}

function Reading({ estimate, unit, label }: { estimate: Estimate; unit: string; label: string }) {
  const format = (n: number) =>
    unit === '%'
      ? percentLabel(n)
      : (n < 1 ? Number(n.toPrecision(3)) : rounded(n, 2)) + ' ' + unit;
  return (
    <div className="rounded-lg bg-surface p-3 tabular-nums">
      <p>{label}</p>
      <strong className="text-xl">{format(estimate.value)}</strong>
      {unit === '%' && <p>{ordering(estimate)}</p>}
      <p className="text-xs">
        Placement range ≈ {format(estimate.low)} to {format(estimate.high)}
      </p>
    </div>
  );
}

function LengthRow({ line, max, margin }: { line: GuideLength; max: number; margin: number }) {
  const low = Math.max(0, line.pixels - margin);
  const position = (n: number) => (100 * n) / max + '%';
  return (
    <div>
      <div className="flex flex-wrap justify-between gap-x-2 tabular-nums">
        <span>Line {line.number}</span>
        <span>{rounded(line.pixels, 2)} px</span>
      </div>
      <div className="relative my-2 h-2 rounded-full bg-surface" aria-hidden="true">
        <div
          className="h-full rounded-full"
          style={{ backgroundColor: line.colour, width: position(line.pixels) }}
        />
        {margin > 0 && (
          <div
            className="absolute -top-1 h-4 border-x-2 border-token-text bg-canvas/40"
            style={{ left: position(low), width: position(line.pixels + margin - low) }}
          />
        )}
      </div>
    </div>
  );
}

function KnownLength({
  reference,
  target,
  radius,
}: {
  reference: GuideLength;
  target: GuideLength;
  radius: number | null;
}) {
  const [checked, check] = useState(false);
  const [value, set] = useState('');
  const [unit, select] = useState('cm');
  const known = decimal(value);
  const valid = known !== null && known > 0;
  const result =
    radius !== null && valid
      ? compareLengths(reference.pixels, target.pixels, radius, known)
      : null;
  return (
    <div className="space-y-2 border-t border-token-border pt-2">
      <p className="font-semibold">Use a known length</p>
      <p>
        Only with a fixed camera, unchanged zoom and negligible lens distortion. Never infer depth
        or 3D motion.
      </p>
      <label className="flex min-h-11 items-center gap-2">
        <input
          type="checkbox"
          className="sidekick-focus-ring size-5 shrink-0"
          checked={checked}
          onChange={(e) => {
            check(e.target.checked);
            set('');
          }}
        />
        Both lines lie in the same plane parallel to the camera sensor.
      </label>
      {checked && (
        <>
          <p>Reference · Line {reference.number}</p>
          <div className="grid grid-cols-[minmax(0,1fr)_auto] gap-2">
            <label className="min-w-0 flex-auto">
              Known length
              <Input
                inputMode="decimal"
                maxLength={12}
                className="block w-full min-w-0"
                value={value}
                onChange={(e) => set(e.target.value)}
                aria-invalid={!valid}
              />
            </label>
            <label>
              Unit
              <Select
                className="block"
                value={unit}
                onChange={(e) => {
                  select(e.target.value);
                  set('');
                }}
              >
                {['cm', 'in', 'mm', 'm'].map((u) => (
                  <option key={u}>{u}</option>
                ))}
              </Select>
            </label>
          </div>
          <div role="status">
            {!valid ? (
              <p>Enter a positive length without thousands separators.</p>
            ) : (
              result && (
                <Reading
                  estimate={result}
                  label={'Line ' + target.number + ' in this plane'}
                  unit={unit}
                />
              )
            )}
          </div>
        </>
      )}
    </div>
  );
}

/** The parent resets the pair on every guide edit and clip change. */
export function LineComparison({ marks }: { marks: readonly Mark[] }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const lines = lineLengths(marks);
  const [first, setFirst] = useState<number>();
  const [second, setSecond] = useState<number>();
  const [tolerance, change] = useState('2');
  if (lines.length < 2) return null;
  const reference = lines.find((l) => l.number === first) ?? lines[0];
  const target =
    lines.find((l) => l.number === second && l !== reference) ??
    lines.find((l) => l !== reference)!;
  const radius = decimal(tolerance);
  const percent =
    radius === null ? null : compareLengths(reference.pixels, target.pixels, radius, 100);
  const margin = 2 * (radius ?? 0);
  const max = Math.max(reference.pixels, target.pixels) + margin;
  const option = (line: GuideLength) => (
    <option key={line.number} value={line.number}>
      Line {line.number}
    </option>
  );
  return (
    <>
      <Button
        variant="secondary"
        className="max-w-full whitespace-normal"
        aria-haspopup="dialog"
        onClick={() => dialog.current?.showModal()}
      >
        Compare Lengths
      </Button>
      <dialog
        ref={dialog}
        aria-label="Compare lengths"
        className="m-auto max-h-[94dvh] w-[96vw] max-w-3xl overflow-auto rounded-xl bg-canvas p-4 text-sm text-token-text wrap-anywhere backdrop:bg-black/75"
      >
        <div className="mb-4 flex items-center justify-between gap-3">
          <h2 className="text-lg font-semibold">Compare lengths</h2>
          <Button variant="secondary" onClick={() => dialog.current?.close()}>
            Close
          </Button>
        </div>
        <div className="grid gap-4 md:grid-cols-2">
          <div className="space-y-3">
            <div className="flex flex-wrap gap-2">
              <label className="min-w-0 flex-auto">
                Reference
                <Select
                  className="block w-full"
                  value={reference.number}
                  onChange={(e) => {
                    const n = Number(e.target.value);
                    setFirst(n);
                    setSecond(n === target.number ? reference.number : target.number);
                  }}
                >
                  {lines.map(option)}
                </Select>
              </label>
              <label className="min-w-0 flex-auto">
                Compare
                <Select
                  className="block w-full"
                  value={target.number}
                  onChange={(e) => setSecond(Number(e.target.value))}
                >
                  {lines.filter((line) => line !== reference).map(option)}
                </Select>
              </label>
            </div>
            <LengthRow line={reference} max={max} margin={margin} />
            <LengthRow line={target} max={max} margin={margin} />
            <label className="block">
              Endpoint radius (px)
              <Input
                className="block w-full"
                inputMode="decimal"
                maxLength={8}
                value={tolerance}
                onChange={(e) => change(e.target.value)}
                aria-invalid={!percent}
              />
            </label>
            <div role="status">
              {percent ? (
                <Reading
                  estimate={percent}
                  label={'Line ' + target.number + ' relative to Line ' + reference.number}
                  unit="%"
                />
              ) : (
                <p>
                  {radius === null
                    ? 'Enter a nonnegative radius in image pixels.'
                    : 'Choose a longer reference or reduce the radius. The reference could shrink to zero.'}
                </p>
              )}
            </div>
            <p className="text-xs">
              The end marks show how far each length could vary if every endpoint moves by up to the
              radius in image pixels. This range covers placement only. It assumes the known length
              is exact.
            </p>
          </div>
          <KnownLength
            key={reference.number + '-' + target.number}
            reference={reference}
            target={target}
            radius={radius}
          />
        </div>
      </dialog>
    </>
  );
}
