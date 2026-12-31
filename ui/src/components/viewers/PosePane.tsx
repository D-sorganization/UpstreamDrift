import { useMemo, type ReactNode } from 'react';
import type { DisplayPose } from './useDisplayPose';
import type { KinematicsDocument } from './kinematicsDocument';
import {
  axisPairs,
  clipProjection,
  HEIGHT,
  historyStart,
  travel,
  WIDTH,
  type Plane,
  type PoseSettings,
} from './poseTrail';

interface Props {
  data: KinematicsDocument;
  frame: number;
  display?: DisplayPose;
  settings: PoseSettings;
  change: (next: PoseSettings) => void;
  seek: (frame: number) => void;
  children: ReactNode;
}

const CONTROL =
  'sidekick-focus-ring min-h-11 min-w-0 rounded border border-(--sidekick-color-border) bg-(--sidekick-color-surface) px-2';
const CURRENT = '#c9f6ff';
const PIN = '#ffbe67';
const TRACE = '#33dfc0';

function signed(value: number, decimals: number) {
  const magnitude = Math.abs(value).toFixed(decimals);
  return (Number(magnitude) === 0 ? '' : value < 0 ? '-' : '+') + magnitude;
}

function Projection({
  data,
  display,
  frame,
  settings,
  plane,
}: Pick<Props, 'data' | 'frame' | 'settings' | 'display'> & { plane: Plane }) {
  const { point, scale } = useMemo(() => clipProjection(data, plane), [data, plane]);
  const parents = useMemo(() => {
    const index = new Map(data.joints.map(({ name }, i) => [name, i]));
    return data.joints.map(({ parent }) => (parent === null ? null : index.get(parent)));
  }, [data]);
  const { pin, joint, milliseconds } = settings;
  const start = historyStart(frame, data.frame_rate_hz, milliseconds);
  if (!scale) return <p role="alert">Coordinates exceed the projection range.</p>;
  const trail = [];
  for (let i = start; i <= frame; i++) trail.push(point(data.frames[i][joint]).join(','));
  const name = data.joints[joint].name;
  const sample = display?.status === 'Interpolated'
    ? `between frames ${frame + 1} and ${frame + 2}`
    : `of frame ${frame + 1}`;
  const unit = 10 ** Math.floor(Math.log10(94 / scale));
  const metres = [5, 2, 1].find((m) => m * unit * scale <= 94)! * unit;
  const length = metres * scale;

  const draw = (index: number, pinned: boolean) => {
    const positions = (pinned || !display ? data.frames[index] : display.points).map(point);
    const [x, y] = positions[joint];
    const segments = positions.map((end, i) => {
      const parent = parents[i];
      return parent == null ? '' : 'M' + positions[parent].join(',') + 'L' + end.join(',');
    });
    return (
      <g fill={pinned ? 'none' : CURRENT} stroke={pinned ? PIN : CURRENT} strokeWidth={2}>
        <path
          d={segments.join('')}
          fill="none"
          strokeDasharray={pinned ? '5 4' : undefined}
          opacity={0.85}
        />
        {positions.map(([cx, cy], i) => (
          <circle key={data.joints[i].name} cx={cx} cy={cy} r={pinned ? 4 : 2.5} />
        ))}
        <circle
          cx={x}
          cy={y}
          r={pinned ? 10 : 7}
          stroke={pinned ? PIN : TRACE}
          strokeWidth={3}
          fill="none"
        />
      </g>
    );
  };

  return (
    <svg
      role="img"
      aria-label={`${plane} projection ${sample}. ${name} from frame ${start + 1}.${pin === null ? '' : ' Pinned frame ' + (pin + 1) + '.'}`}
      className="block h-80 w-full rounded md:h-96"
      style={{ backgroundColor: '#0d2030' }}
      viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
    >
      <g fill={CURRENT} fontSize={17}>
        <text x={16} y={24}>
          {plane[0]} → · {plane[1]} ↑
        </text>
        {pin !== null && (
          <text x={WIDTH / 2} y={24} fill={PIN} textAnchor="middle">
            Pin {pin + 1}
          </text>
        )}
        <text x={WIDTH - 16} y={24} textAnchor="end">
          Frame {frame + 1}
        </text>
        <path stroke={CURRENT} strokeWidth={2} d={`M16 338v6m0 -3h${length}m0 -3v6`} />
        <text x={26 + length} y={346}>
          {Number(metres.toPrecision(2))} m
        </text>
        <text x={WIDTH - 16} y={346} fill={TRACE} textAnchor="end">
          {milliseconds ? `Trail · ${start + 1}–${frame + 1}` : 'Trail off'}
        </text>
      </g>
      {pin !== null && draw(pin, true)}
      {milliseconds > 0 && (
        <polyline
          data-testid="joint-trail"
          points={trail.join(' ')}
          fill="none"
          stroke={TRACE}
          strokeWidth={3.5}
          strokeLinejoin="round"
          strokeLinecap="round"
        />
      )}
      {draw(frame, false)}
    </svg>
  );
}

function Difference({
  data,
  frame,
  joint,
  pin,
}: Pick<Props, 'data' | 'frame'> & { joint: number; pin: number }) {
  const { elapsed, distance, delta } = travel(data, joint, pin, frame);
  if (!Number.isFinite(elapsed) || !Number.isFinite(distance))
    return <p role="alert">Difference outside numeric range.</p>;
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-1 tabular-nums">
      <strong>
        {data.joints[joint].name} · From Frame {pin + 1}
      </strong>
      <span>{signed(elapsed, 1)} ms</span>
      <span>
        3D Displacement <b>{distance.toFixed(3)} m</b>
      </span>
      {delta.map((d, i) => (
        <span key={i}>
          {'XYZ'[i]} {signed(d, 3)} m
        </span>
      ))}
    </div>
  );
}

/** Keep the current orbit view as default and allow metric pose review without WebGL. */
export function PosePane({ data, frame, display, settings, change, seek, children }: Props) {
  const { camera, joint, milliseconds, pin } = settings;
  return (
    <div className="grid min-w-0 gap-2 md:col-span-2">
      <div className="flex flex-wrap items-center gap-2">
        <label className="flex items-center gap-2">
          Camera
          <select
            value={camera}
            className={CONTROL}
            onChange={(e) => change({ ...settings, camera: e.target.value as PoseSettings['camera'] })}
          >
            <option value="orbit">Orbit in 3D</option>
            {axisPairs(data.up_axis).map((p) => (
              <option key={p} value={p}>
                {p} Plane
              </option>
            ))}
          </select>
        </label>
        {camera !== 'orbit' && (
          <>
            <button
              type="button"
              className={CONTROL}
              onClick={() => change({ ...settings, pin: frame })}
            >
              Pin Pose
            </button>
            {pin !== null && (
              <>
                <button type="button" className={CONTROL} onClick={() => seek(pin)}>
                  Go to Pin
                </button>
                <button
                  type="button"
                  className={CONTROL}
                  onClick={() => change({ ...settings, pin: null })}
                >
                  Clear Pin
                </button>
              </>
            )}
          </>
        )}
      </div>
      {camera === 'orbit' ? (
        children
      ) : (
        <>
          <Projection data={data} frame={frame} plane={camera} settings={settings} display={display} />
          {display?.status === 'Interpolated' && (
            <p>{display.status}{display.method} · Trail and Pin Use Recorded Frames</p>
          )}
          <div className="grid grid-cols-2 gap-3">
            <label className="grid min-w-0 gap-1">
              Trace Joint
              <select
                className={CONTROL}
                value={joint}
                onChange={(e) => change({ ...settings, joint: Number(e.target.value) })}
              >
                {data.joints.map(({ name }, index) => (
                  <option key={name} value={index}>
                    {name}
                  </option>
                ))}
              </select>
            </label>
            <label className="grid min-w-0 gap-1">
              Trail Length
              <select
                className={CONTROL}
                value={milliseconds}
                onChange={(e) => change({ ...settings, milliseconds: Number(e.target.value) })}
              >
                {[0, 50, 100, 250, 500, 1000].map((t) => (
                  <option key={t} value={t}>
                    {t ? t + ' ms' : 'Off'}
                  </option>
                ))}
              </select>
            </label>
          </div>
          {pin === null ? (
            <p>Pin a pose, then scrub to compare the selected joint.</p>
          ) : (
            <Difference data={data} frame={frame} joint={joint} pin={pin} />
          )}
        </>
      )}
    </div>
  );
}
