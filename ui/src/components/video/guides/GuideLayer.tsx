import { span, type Point, type Size } from './geometry';
import type { Mark } from './marks';

/** Draw the same geometry twice for contrast over both bright and dark footage. */
function Stroke({ mark, preview = false }: { mark: Mark; preview?: boolean }) {
  const { tool, points, colour } = mark;
  if (points.length < 2) return null;
  const [a, b] = points;
  const geometry =
    tool === 'Circle' ? (
      <circle cx={a[0]} cy={a[1]} r={span(a, b)} vectorEffect="non-scaling-stroke" />
    ) : (
      <polyline points={points.map((p) => p.join(',')).join(' ')} vectorEffect="non-scaling-stroke" />
    );
  return (
    <g fill="none" strokeLinejoin="round" strokeLinecap="round" opacity={preview ? 0.7 : 1}>
      <g stroke="#071524" strokeWidth={5}>
        {geometry}
      </g>
      <g stroke={colour} strokeWidth={2.5}>
        {geometry}
      </g>
    </g>
  );
}

/** Match the player's centered contain transform, including on resize. */
export function GuideLayer({
  image,
  marks,
  pending,
  cursor,
}: {
  image: Size;
  marks: Mark[];
  pending: Mark | null;
  cursor: Point;
}) {
  const radius = Math.min(image.width, image.height) * 0.016;
  return (
    <svg
      className="pointer-events-none absolute inset-0 h-full w-full"
      viewBox={`0 0 ${image.width} ${image.height}`}
      preserveAspectRatio="xMidYMid meet"
      role="img"
      aria-label={`Coaching guides · ${marks.length} completed`}
    >
      <svg width={image.width} height={image.height} overflow="hidden">
        {marks.map((mark, i) => (
          <Stroke key={i} mark={mark} />
        ))}
        {pending && (
          <>
            <Stroke preview mark={{ ...pending, points: [...pending.points, cursor] }} />
            {[...pending.points, cursor].map(([x, y], i) => (
              <circle
                key={i}
                cx={x}
                cy={y}
                r={radius}
                stroke="#071524"
                strokeWidth={2}
                vectorEffect="non-scaling-stroke"
                fill={pending.colour}
              />
            ))}
          </>
        )}
      </svg>
    </svg>
  );
}
