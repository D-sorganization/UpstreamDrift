import { useMemo } from 'react';
import type { Point, Vec } from './trc';
import { project, usable, type Registered, type Sample } from './stance';

type Side = 'A' | 'B';
type Screen = (p: Vec) => Vec;
interface Props {
  a: Registered;
  b: Registered;
  poseA: Sample | null;
  poseB: Sample | null;
  marker: string;
  yaw: number;
  pitch: number;
  paired: boolean;
  opacity: number;
}

const SIZE = 500;
const COLOUR = { A: '#5de5db', B: '#ffad66' };

function fit(a: Registered, b: Registered, yaw: number, pitch: number) {
  let x0 = -0.4,
    x1 = 0.4,
    y0 = 0,
    y1 = 1.7;
  for (const clip of [a, b]) {
    const visible = clip.names.map(usable);
    for (const frame of clip.frames)
      frame.points.forEach((p, i) => {
        if (!p || !visible[i]) return;
        const [x, y] = project(p, yaw, pitch);
        x0 = Math.min(x0, x);
        x1 = Math.max(x1, x);
        y0 = Math.min(y0, y);
        y1 = Math.max(y1, y);
      });
  }
  const scale = (SIZE - 64) / Math.max(x1 - x0, y1 - y0);
  const screen: Screen = (p) => {
    const [x, y, d] = project(p, yaw, pitch);
    return [SIZE / 2 + scale * (x - (x0 + x1) / 2), SIZE / 2 - scale * (y - (y0 + y1) / 2), d];
  };
  return { screen, scale };
}

function segment(a: Vec, b: Vec) {
  return { x1: a[0], y1: a[1], x2: b[0], y2: b[1] };
}

function Grid({ screen, scale }: { screen: Screen; scale: number }) {
  const ticks = Array.from({ length: 11 }, (_, i) => (i - 5) * 0.25);
  const origin = screen([0, 0, 0]);
  return (
    <g>
      <rect width={SIZE} height={SIZE} fill="#101f31" />
      <g stroke="#294054" strokeWidth={1}>
        {ticks.map((t) => (
          <g key={t}>
            <line {...segment(screen([-1.25, t, 0]), screen([1.25, t, 0]))} />
            <line {...segment(screen([t, -1.25, 0]), screen([t, 1.25, 0]))} />
          </g>
        ))}
      </g>
      <line {...segment(origin, screen([0, 0, 2]))} stroke="#506479" strokeDasharray="4 6" />
      <g transform="translate(18 474)" fill="#c4d2e1">
        <path
          d={`M0 0v6h${scale * 0.25}v-6`}
          fill="none"
          stroke="currentColor"
          color="#c4d2e1"
          strokeWidth="2"
        />
        <text x={scale * 0.25 + 8} y={8} fontSize={15}>
          25 cm
        </text>
      </g>
    </g>
  );
}

const SEGMENTS = [
  ['WaistLeft', 'WaistRight'],
  ['LShoulderBack', 'RShoulderBack'],
  ['WaistLeft', 'LShoulderBack'],
  ['WaistRight', 'RShoulderBack'],
  ['BackLeft', 'BackTop'],
  ['BackRight', 'BackTop'],
  ['LShoulderBack', 'LElbowOut'],
  ['LElbowOut', 'LWristTop'],
  ['RShoulderBack', 'RElbowOut'],
  ['RElbowOut', 'RWristTop'],
  ['WaistLeft', 'LKneeOut'],
  ['LKneeOut', 'LAnkleOut'],
  ['LAnkleOut', 'LToeIn'],
  ['WaistRight', 'RKneeOut'],
  ['RKneeOut', 'RAnkleOut'],
  ['RAnkleOut', 'RToeIn'],
];

/** Strict centroid. Withholding an incomplete cluster prevents a change of point during dropout. */
function centre(points: Point[]): Point {
  const result: Vec = [0, 0, 0];
  for (const p of points) {
    if (!p) return null;
    for (let i = 0; i < 3; i++) result[i] += p[i] / points.length;
  }
  return result;
}

function rig(clip: Registered, pose: Sample | null, screen: Screen, side: Side, marker: string) {
  const points = new Map<string, Vec>();
  pose?.frame.points.forEach((p, i) => {
    const name = clip.names[i];
    if (p && usable(name)) points.set(name, screen(p));
  });
  const get = (name: string) => points.get(name) ?? null;
  const cluster = (id: number) => centre([1, 2, 3].map((j) => get(`Marker_${id}:${id}:${j}`)));
  const links = SEGMENTS.flatMap(([a, b]) => {
    const start = get(a),
      end = get(b);
    return start && end ? [{ key: a + '-' + b, start, end, depth: start[2] + end[2] }] : [];
  }).sort((a, b) => a.depth - b.depth);
  const head = centre([get('HeadTop'), get('HeadFront'), get('HeadSide')]);
  const wrist = centre([get('LWristTop'), get('RWristTop')]);
  return { side, links, points, head, wrist, focus: get(marker), grip: cluster(3), club: cluster(2) };
}

type Rig = ReturnType<typeof rig>;

function Body({ body, opacity, scale }: { body: Rig; opacity: number; scale: number }) {
  const { side, links, points, grip, club, head, wrist } = body;
  const back = points.get('BackTop');
  const top = points.get('HeadTop');
  const radius =
    head && top ? Math.hypot(top[0] - head[0], top[1] - head[1], scale * (top[2] - head[2])) : 0;
  const colour = COLOUR[side];
  return (
    <g opacity={opacity} fill={colour} stroke={colour}>
      {head && (
        <>
          {back && <line {...segment(back, head)} strokeWidth={3} />}
          <circle data-head="" cx={head[0]} cy={head[1]} r={radius} fillOpacity={0.2} strokeWidth={2} />
        </>
      )}
      {grip && wrist && (
        <line data-wrist-guide="" {...segment(wrist, grip)} strokeDasharray="3 3" strokeWidth={2} />
      )}
      {links.map(({ key, start, end }) => (
        <line
          key={key}
          {...segment(start, end)}
          strokeLinecap="round"
          strokeWidth="5"
          strokeOpacity={0.8}
        />
      ))}
      {grip && club && (
        <g>
          <line data-shaft="" {...segment(grip, club)} strokeWidth={2.5} />
          <circle cx={club[0]} cy={club[1]} r={5} />
        </g>
      )}
      {Array.from(points, ([name, p]) => (
        <circle key={name} cx={p[0]} cy={p[1]} r={3} stroke="#101f31" strokeWidth="1">
          <title>
            {side} · {name}
          </title>
        </circle>
      ))}
    </g>
  );
}

function Selection({ body }: { body: Rig }) {
  const { side, focus } = body;
  if (!focus) return null;
  return (
    <circle
      data-focus={side}
      cx={focus[0]}
      cy={focus[1]}
      r={6}
      fill={COLOUR[side]}
      stroke="white"
      strokeWidth="2"
    />
  );
}

/** Both recordings share a single orthographic camera and a fixed metre-to-screen scale. */
export function OpticalScene({ a, b, poseA, poseB, yaw, pitch, marker, paired, opacity }: Props) {
  const view = useMemo(() => fit(a, b, yaw, pitch), [a, b, yaw, pitch]);
  const first = rig(a, poseA, view.screen, 'A', marker),
    second = rig(b, poseB, view.screen, 'B', marker);
  const panes = paired ? [[first], [second]] : [[first, second]];
  return (
    <div className={paired ? 'grid gap-2 sm:grid-cols-2' : ''}>
      {panes.map((bodies) => {
        const label = paired
          ? bodies[0].side === 'A'
            ? 'A · Reference'
            : 'B · Player'
          : 'Overlay · A and B';
        return (
          <svg
            key={label}
            aria-label={label}
            role="img"
            className="block w-full max-h-[55vh] rounded-xl bg-[#101f31]"
            viewBox={`0 0 ${SIZE} ${SIZE}`}
          >
            <Grid {...view} />
            <text x={16} y={24} fontSize={16} fill="#c4d2e1">
              {label}
            </text>
            {bodies.map((body) => (
              <Body
                scale={view.scale}
                key={body.side}
                body={body}
                opacity={!paired && body.side === 'A' ? opacity : 1}
              />
            ))}
            {!paired && first.focus && second.focus && (
              <line
                data-separation=""
                stroke="white"
                strokeWidth="2"
                strokeDasharray="4 3"
                {...segment(first.focus, second.focus)}
              />
            )}
            {bodies.map((body) => (
              <Selection key={body.side} body={body} />
            ))}
          </svg>
        );
      })}
    </div>
  );
}
