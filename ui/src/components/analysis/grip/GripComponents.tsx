import { useMemo, useState, type PointerEvent } from 'react';
import type { GripWrenchResponse } from '@/api/gripWrench';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { componentClock, componentPlot, quantities, type ComponentClock } from './gripProfile';

type Quantity = keyof typeof quantities;
type Props = { data: GripWrenchResponse; frame: 'world' | 'club' };
const marker = [
  { color: '#1B6C99', width: 10 },
  { color: 'white', width: 6 },
];
const format = (v: number) => String(Number(v.toPrecision(5)));
const signed = (v: number) => (v < 0 ? '−' : v > 0 ? '+' : '') + format(Math.abs(v));

function SampleControls({
  clock,
  index,
  seek,
}: {
  clock: ComponentClock;
  index: number;
  seek: (index: number) => void;
}) {
  const { t, impact, startIndex } = clock;
  const number = `Sample ${index + 1} of ${t.length}`;
  const time = `${format(t[index])} s`;
  const offset = impact === null ? '' : `${signed((t[index] - impact) * 1000)} ms from impact`;
  return (
    <div>
      <div className="flex flex-wrap justify-between gap-x-2">
        <span>{number}</span>
        <span>{time}</span>
      </div>
      {t.length > 1 && (
        <input
          type="range"
          min={0}
          max={t.length - 1}
          step={1}
          className="h-11 w-full accent-sky-300"
          aria-label="Grip Sample"
          aria-valuetext={[number, time, offset].filter(Boolean).join(', ')}
          value={index}
          onChange={(e) => seek(Number(e.target.value))}
        />
      )}
      {impact !== null && (
        <div className="flex flex-wrap items-center justify-between gap-1">
          <span className="text-amber-200">{offset}</span>
          <Button size="sm" variant="secondary" onClick={() => seek(startIndex)}>
            Nearest Impact
          </Button>
        </div>
      )}
    </div>
  );
}

function Inspector({ data, frame, clock }: Props & { clock: ComponentClock }) {
  const [quantity, setQuantity] = useState<Quantity>('couple_nm');
  const [index, seek] = useState(clock.startIndex);
  const local = frame === 'club' && quantity === 'couple_nm';
  const key = local ? 'couple_local_nm' : quantity;
  const plot = useMemo(() => componentPlot(data, clock, key), [data, clock, key]);
  const { t, fraction, impactFraction } = clock;
  const cursor = fraction(t[index]) * 300;
  const reason = data.unavailable_reasons?.[index];
  const split = data.split_method_by_sample?.[index];
  const select = (e: PointerEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width > 0) seek(clock.nearest((e.clientX - rect.left) / rect.width));
  };

  return (
    <div className="space-y-3 rounded-lg bg-black/25 p-3 text-xs text-white tabular-nums">
      <label className="flex flex-col gap-1">
        Grip Quantity
        <Select
          inputSize="sm"
          className="min-w-0 w-full"
          value={quantity}
          onChange={(e) => setQuantity(e.target.value as Quantity)}
        >
          {Object.entries(quantities).map(([id, name]) => (
            <option key={id} value={id}>
              {name}
            </option>
          ))}
        </Select>
      </label>
      <div className="flex flex-wrap justify-between gap-1 font-medium">
        <span>{local ? 'Club' : 'World'} Axes</span>
        {plot && (
          <span>
            Scale ±{format(plot.limit)} {plot.unit}
          </span>
        )}
      </div>
      {plot ? (
        <>
          {plot.rows.map(({ axis, path, values }) => {
            const value = values[index];
            const reading = value === null ? 'Gap' : signed(value) + ' ' + plot.unit;
            return (
              <div key={axis}>
                <div className="flex justify-between font-semibold">
                  <span>{axis}</span>
                  <span>{reading}</span>
                </div>
                <svg
                  role="img"
                  aria-label={axis + ' · ' + reading}
                  viewBox="0 0 300 70"
                  preserveAspectRatio="none"
                  className="block h-20 w-full cursor-crosshair touch-pan-y overflow-visible"
                  onPointerDown={(e) => {
                    e.currentTarget.setPointerCapture(e.pointerId);
                    select(e);
                  }}
                  onPointerMove={(e) => {
                    if (e.currentTarget.hasPointerCapture(e.pointerId)) select(e);
                  }}
                >
                  <rect y={5} width={300} height={60} fill="white" opacity={0.04} />
                  <path d="M0 35H300" stroke="white" opacity={0.4} />
                  {impactFraction !== null && (
                    <path
                      d={`M${300 * impactFraction} 0v70`}
                      stroke="#fcd34d"
                      strokeDasharray="3 3"
                      vectorEffect="non-scaling-stroke"
                    />
                  )}
                  <path
                    transform="translate(0,5)"
                    d={path}
                    stroke="#56B4E9"
                    fill="none"
                    strokeWidth={2}
                    vectorEffect="non-scaling-stroke"
                    strokeLinecap="round"
                  />
                  <path d={`M${cursor} 5v60`} stroke="white" vectorEffect="non-scaling-stroke" />
                  {value !== null &&
                    // Round caps stay circular while the strip stretches with the page.
                    marker.map(({ color, width }) => (
                      <path
                        key={color}
                        d={`M${cursor} ${35 - (value / plot.limit) * 30}h0`}
                        stroke={color}
                        strokeWidth={width}
                        strokeLinecap="round"
                        vectorEffect="non-scaling-stroke"
                      />
                    ))}
                </svg>
              </div>
            );
          })}
          <div className="flex flex-wrap justify-between gap-1">
            <span>{format(t[0])} s</span>
            {impactFraction !== null && <span className="text-amber-200">┄ Impact</span>}
            {t.length > 1 && <span>{format(t[t.length - 1])} s</span>}
          </div>
          <SampleControls clock={clock} index={index} seek={seek} />
          <p>Sample Split · {split || 'Unreported'}</p>
          {reason && <p>{reason}</p>}
        </>
      ) : (
        <p role="status">No verified components for this quantity and frame.</p>
      )}
      <p className="text-white/80">
        Loads applied to the club. Above the centre line is positive. Only the equivalent couple
        follows the frame selector. An allocation is a model estimate.
      </p>
    </div>
  );
}

export function GripComponents(props: Props) {
  const [open, setOpen] = useState(false);
  const clock = useMemo(() => (open ? componentClock(props.data) : null), [open, props.data]);
  return (
    <details className="mb-3 break-words" onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary className="cursor-pointer py-3 text-sm font-semibold text-white">
        Signed Grip Components
      </summary>
      {open &&
        (clock ? (
          <Inspector {...props} clock={clock} />
        ) : (
          <p role="status">A finite, increasing sample clock is required.</p>
        ))}
    </details>
  );
}
