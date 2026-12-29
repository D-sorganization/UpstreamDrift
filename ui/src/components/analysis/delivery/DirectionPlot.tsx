import { bearing, ray, type View } from './reference';

interface Props {
  view: View;
  travel: number | null;
  normal: number | null;
}

function Vector({ angle, view, face }: { angle: number; view: View; face: boolean }) {
  const [x, y] = ray(view, angle, face ? 62 : 80);
  return (
    <g
      data-vector={face ? 'face' : 'travel'}
      fill="currentColor"
      className={face ? 'text-[color:var(--sidekick-color-warning)]' : 'text-[color:var(--sidekick-color-info)]'}
    >
      <line
        x2={x}
        y2={y}
        stroke="currentColor"
        strokeWidth="3"
        strokeDasharray={face ? '6 3' : undefined}
      />
      {face ? (
        <rect x={x - 4.5} y={y - 4.5} width={9} height={9} />
      ) : (
        <circle cx={x} cy={y} r={5} />
      )}
    </g>
  );
}

/** Two projections with a single zero direction. Angles are drawn at true scale. */
export function DirectionPlot({ view, travel, normal }: Props) {
  const plan = view === 'overhead';
  return (
    <figure className="min-w-0">
      <figcaption className="text-center font-medium">{plan ? 'Overhead' : 'Elevation'}</figcaption>
      <svg
        viewBox="-104 -104 208 208"
        className="mx-auto block w-full max-w-44"
        role="img"
        aria-label={plan ? 'Overhead directions' : 'Elevation angles'}
      >
        <circle r={84} fill="none" stroke="currentColor" opacity=".2" />
        {Array.from({ length: 24 }, (_, i) => {
          const [x1, y1] = ray(view, i * 15, i % 3 === 0 ? 74 : 79);
          const [x2, y2] = ray(view, i * 15, 84);
          return (
            <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke="currentColor" opacity=".4" />
          );
        })}
        <path d="M-84 0H84 M0 -84V84" stroke="currentColor" opacity=".4" strokeDasharray="3 4" />
        <text x={0} y={-90} fontSize={14} textAnchor="middle" fill="currentColor">
          {plan ? 'Aim' : 'Up'}
        </text>
        <text x={94} y={5} fontSize={14} textAnchor="middle" fill="currentColor">
          {plan ? 'R' : '→'}
        </text>
        {travel !== null && <Vector angle={travel} view={view} face={false} />}
        {normal !== null && <Vector angle={normal} view={view} face />}
        <circle r={4} fill="currentColor" />
      </svg>
      <dl className="space-y-2 text-xs tabular-nums">
        <div>
          <dt className="text-[color:var(--sidekick-color-info)]">
            <span aria-hidden="true">● </span>
            {plan ? 'Club path' : 'Attack'}
          </dt>
          <dd className="text-sm font-semibold">{bearing(travel, view)}</dd>
        </div>
        <div>
          <dt className="text-[color:var(--sidekick-color-warning)]">
            <span aria-hidden="true">■ </span>
            {plan ? 'Face normal' : 'Dynamic loft'}
          </dt>
          <dd className="text-sm font-semibold">{bearing(normal, view)}</dd>
        </div>
      </dl>
    </figure>
  );
}
