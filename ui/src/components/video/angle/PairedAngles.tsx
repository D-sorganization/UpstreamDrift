import type { ReactNode } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { angleAt, angleName, formatAngle, validScore, type Reading, type Unit } from './series';
import type { AngleLayout, Order } from './useAngleLayout';
import { colors } from './palette';

type Side = 'left' | 'right';

type Pair = readonly [Side, Side];
type Labels = readonly [string, string];
const joints = ['elbow', 'shoulder', 'hip', 'knee'] as const;
const labels: Record<Order, Labels> = {
  unassigned: ['Left', 'Right'],
  left: ['Lead · L', 'Trail · R'],
  right: ['Lead · R', 'Trail · L'],
};

interface Props {
  layout: AngleLayout;
  frame: Reading | null;
  available?: boolean;
  children: ReactNode;
}

/** Same-frame left/right readings on an invariant 0 to pi scale. */
function Joint({
  joint,
  values,
  names,
  unit,
}: {
  joint: (typeof joints)[number];
  values: readonly (number | null)[];
  names: Labels;
  unit: Unit;
}) {
  const [a, b] = values;
  const name = joint[0].toUpperCase() + joint.slice(1);
  const displayA = formatAngle(a, unit),
    displayB = formatAngle(b, unit);
  const asDegrees = (v: number) => (180 * v) / Math.PI;
  const x = a === null ? null : asDegrees(a),
    y = b === null ? null : asDegrees(b);
  const gap = a === null || b === null ? null : b - a;
  const difference = formatAngle(gap, unit);
  const positive = gap !== null && gap > 0 && difference !== formatAngle(0, unit);
  return (
    <div role="group" aria-label={name} className="border-t border-token-border pt-2">
      <h4 className="font-medium">{name}</h4>
      <svg
        viewBox="-7 0 194 31"
        className="block w-full"
        role="img"
        aria-label={names[0] + ' ' + displayA + ', ' + names[1] + ' ' + displayB}
      >
        <path d="M0 16H180M0 11V21M90 5V27M180 11V21" stroke="currentColor" opacity=".32" />
        {x !== null && y !== null && (
          <line x1={x} y1={9} x2={y} y2={23} stroke="currentColor" strokeWidth="1.5" />
        )}
        {x !== null && <circle cx={x} cy={9} r="4.5" fill={colors[0]} />}
        {y !== null && (
          <polygon
            transform={`translate(${y} 23)`}
            points="0,-5.5 5.5,0 0,5.5 -5.5,0"
            fill={colors[1]}
          />
        )}
      </svg>
      <div className="grid grid-cols-3 gap-1 tabular-nums text-xs">
        <span>{displayA}</span>
        <span className="text-center">{displayB}</span>
        <span className="text-right">
          {positive ? '+' : ''}
          {difference}
        </span>
      </div>
    </div>
  );
}

function PairedAngles({ frame, layout }: Pick<Props, 'frame' | 'layout'>) {
  const { order, unit, change } = layout;
  const sides: Pair = order === 'right' ? ['right', 'left'] : ['left', 'right'];
  const names = labels[order];
  const lookup = (name: string) => (frame ? angleAt([frame], name, 0) : null);
  return (
    <div className="space-y-2 text-sm text-token-text">
      <div className="grid grid-cols-[minmax(0,1fr)_auto] gap-2 text-xs">
        <label>
          Lead side
          <Select
            value={order}
            className="mt-1 block w-full"
            inputSize="sm"
            onChange={(e) => {
              const v = e.target.value;
              if (v === 'unassigned' || v === 'right' || v === 'left') change({ order: v });
            }}
          >
            <option value="unassigned">Unassigned</option>
            <option value="left">Left leads</option>
            <option value="right">Right leads</option>
          </Select>
        </label>
        <label>
          Units
          <Select
            value={unit}
            className="mt-1 block"
            inputSize="sm"
            onChange={(e) => change({ unit: e.target.value === 'rad' ? 'rad' : 'deg' })}
          >
            <option value="deg">Degrees</option>
            <option value="rad">Radians</option>
          </Select>
        </label>
      </div>
      {!frame ? (
        <p>No measured angles at this time</p>
      ) : (
        <>
          <p className="text-xs text-token-muted">
            {Number.isFinite(frame.timestamp) ? frame.timestamp.toFixed(3) + ' s' : 'Unknown time'}
            {' · Frame confidence '}
            {validScore(frame.confidence) ? (frame.confidence * 100).toFixed(1) + '%' : '—'}
          </p>
          <div className="grid grid-cols-3 items-center gap-1 text-xs">
            <span>
              <span aria-hidden="true" style={{ color: colors[0] }}>
                ●{' '}
              </span>
              {names[0]}
            </span>
            <span className="text-center">
              <span aria-hidden="true" style={{ color: colors[1] }}>
                ◆{' '}
              </span>
              {names[1]}
            </span>
            <span className="text-right">{order === 'unassigned' ? 'Right − left' : 'Trail − lead'}</span>
          </div>
          <div className="flex justify-between text-xs text-token-muted">
            {unit === 'deg' ? (
              <>
                <span>0°</span>
                <span>90°</span>
                <span>180°</span>
              </>
            ) : (
              <>
                <span>0</span>
                <span>π/2</span>
                <span>π rad</span>
              </>
            )}
          </div>
          {joints.map((joint) => (
            <Joint
              key={joint}
              joint={joint}
              unit={unit}
              names={names}
              values={sides.map((side) => lookup(side + '_' + joint + '_flexion'))}
            />
          ))}
          <div className="flex flex-wrap justify-between gap-1 border-t border-token-border pt-2 text-xs">
            <span>{angleName('trunk_rotation')}</span>
            <span>{formatAngle(lookup('trunk_rotation'), unit)}</span>
          </div>
          <p className="text-xs text-token-muted">
            Included angles. A straight elbow reads {unit === 'deg' ? '180°' : 'π rad'}. A dash
            means a reading is missing or outside the scale. The shoulder–hip line angle uses the
            image plane.
          </p>
        </>
      )}
    </div>
  );
}

export function FrameAngleModes({ frame, layout, available = true, children }: Props) {
  const { paired, change } = layout;
  if (!available) return <div className="min-w-0 flex-1 p-4">{children}</div>;
  return (
    // Bottom space lets the caption scroll clear of the floating backend status button.
    <div className="min-w-0 flex-1 p-4 pb-16">
      <div role="group" aria-label="Frame angle layout" className="mb-3 flex flex-wrap gap-1">
        <Button
          variant={paired ? 'secondary' : 'primary'}
          size="sm"
          className="min-h-10 flex-1"
          aria-pressed={!paired}
          onClick={() => change({ paired: false })}
        >
          Frame bars
        </Button>
        <Button
          variant={paired ? 'primary' : 'secondary'}
          size="sm"
          className="min-h-10 flex-1"
          aria-pressed={paired}
          onClick={() => change({ paired: true })}
        >
          Paired angles
        </Button>
      </div>
      {paired ? <PairedAngles frame={frame} layout={layout} /> : children}
    </div>
  );
}
