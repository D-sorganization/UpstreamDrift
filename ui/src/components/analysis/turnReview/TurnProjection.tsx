import { labels, type TurnEvent, type TurnSource, type UpperLine } from './turns';

const pelvisColor = 'var(--sidekick-color-info)';
const upperColor = 'var(--sidekick-color-warning)';

function degrees(value: number | null) {
  if (value === null) return 'Unavailable';
  const text = value.toFixed(1);
  return (text === '-0.0' ? '0.0' : text.replace('-', '−')) + '°';
}

type ProjectionProps = {
  upper: UpperLine;
  hip: number | null;
  torso: number | null;
  split: number | null;
};

/** Preserve the direction of the reported angle, including when it crosses baseline. */
function SeparationArc({ hip, split }: { hip: number; split: number }) {
  if (!split || Math.abs(split) >= 360) return null;
  const r = 40;
  const theta = (split * Math.PI) / 180;
  const arc = `M${r} 0 A${r} ${r} 0 ${Math.abs(split) > 180 ? 1 : 0} ${split > 0 ? 1 : 0} ${Math.cos(theta) * r} ${Math.sin(theta) * r}`;
  return (
    <path
      data-line="separation"
      transform={`rotate(${hip})`}
      d={`${arc} L0 0Z`}
      fill="currentColor"
      fillOpacity={0.14}
      stroke="currentColor"
      strokeWidth={1.4}
    />
  );
}

/** The right endpoint of the horizontal address baseline rotates clockwise for positive yaw. */
function Dial({ upper, hip, torso, split }: ProjectionProps) {
  const name = `Pelvis ${degrees(hip)} · ${labels[upper]} ${degrees(torso)}`;
  return (
    <svg viewBox="-104 -104 208 208" className="mx-auto w-full max-w-52" role="img" aria-label={name}>
      <circle r={74} fill="none" stroke="currentColor" opacity={0.26} />
      <path d="M-75 0H75 M0 -75V75" stroke="currentColor" strokeDasharray="3 4" opacity={0.4} />
      {Array.from({ length: 24 }, (_, i) => (
        <path
          key={i}
          transform={`rotate(${i * 15})`}
          d={i % 3 ? 'M74 0H70' : 'M74 0H66'}
          stroke="currentColor"
          opacity={0.6}
        />
      ))}
      <g fill="currentColor" fontSize={11} textAnchor="middle">
        <text x={89} y={4}>
          0°
        </text>
        <text x={0} y={-84}>
          −90°
        </text>
        <text x={-88} y={4}>
          180°
        </text>
        <text x={0} y={94}>
          +90°
        </text>
      </g>
      {hip !== null && split !== null && <SeparationArc hip={hip} split={split} />}
      {hip !== null && (
        <g data-line="pelvis" transform={`rotate(${hip})`} stroke={pelvisColor}>
          <path d="M-53 0H53" strokeWidth={5} strokeLinecap="round" />
          <circle cx={53} r={6} fill={pelvisColor} />
        </g>
      )}
      {torso !== null && (
        <g data-line={upper} transform={`rotate(${torso})`} stroke={upperColor}>
          <path d="M-69 0H69" strokeWidth={3} strokeDasharray="7 3" />
          <path d="M75 0L69 -6L63 0L69 6Z" fill={upperColor} />
        </g>
      )}
      <circle r="3.2" fill="currentColor" />
    </svg>
  );
}

function LineDetails({ name, line }: { name: string; line: TurnSource['pelvis'] }) {
  const fraction = line.valid_fraction;
  const filled = line.filled_marker_frames;
  return (
    <p className="wrap-anywhere text-xs text-token-muted">
      <strong>{name}</strong> · {line.points?.join(' / ') ?? 'Landmarks unspecified'} · {line.status}
      {fraction !== null && ` · ${(100 * fraction).toFixed(1)}% valid`}
      {filled !== null && filled > 0 && ` · ${filled} filled marker samples`}
      {line.reason && ` · ${line.reason}`}
    </p>
  );
}

export function TurnProjection({
  name,
  data,
  upper,
  event,
}: {
  name: string;
  data: TurnSource | null;
  upper: UpperLine;
  event: TurnEvent;
}) {
  const key = `${event}_deg` as const;
  const method = upper === 'upper_trunk' ? 'x_factor' : 'x_factor_shoulder_girdle';
  if (!data)
    return <p className="p-4 text-sm text-token-muted">No {name.toLowerCase()} in this receipt.</p>;
  const hip = data.pelvis[key],
    torso = data[upper][key];
  const split = data[method][key];
  return (
    <div
      role="group"
      aria-label={name}
      className="min-w-0 rounded-lg border border-token-border bg-canvas p-3"
    >
      <h4 className="font-semibold">{name}</h4>
      <p className="text-xs text-token-muted wrap-anywhere">{data.source}</p>
      <Dial hip={hip} torso={torso} split={split} upper={upper} />
      <dl className="space-y-1 tabular-nums">
        <div className="flex justify-between gap-2 flex-wrap">
          <dt style={{ color: pelvisColor }}>● Pelvis</dt>
          <dd>{degrees(hip)}</dd>
        </div>
        <div className="flex justify-between gap-2 flex-wrap">
          <dt style={{ color: upperColor }}>◆ {labels[upper]}</dt>
          <dd>{degrees(torso)}</dd>
        </div>
        <div className="flex justify-between gap-2 flex-wrap font-semibold border-t border-token-border pt-1">
          <dt>Separation</dt>
          <dd>{degrees(split)}</dd>
        </div>
      </dl>
      <div className="mt-3 space-y-1">
        <LineDetails name="Pelvis" line={data.pelvis} />
        <LineDetails name={labels[upper]} line={data[upper]} />
        {data[method].reason && (
          <p className="text-xs text-token-muted wrap-anywhere">{data[method].reason}</p>
        )}
      </div>
      <details className="mt-3 text-xs">
        <summary className="cursor-pointer">Independent maxima · address to impact</summary>
        <p className="my-2 text-token-muted">These angles can peak at different times.</p>
        <dl className="tabular-nums">
          {(['pelvis', upper, method] as const).map((line, i) => (
            <div key={line} className="flex flex-wrap justify-between gap-1">
              <dt>{['Pelvis', labels[upper], 'Separation'][i]}</dt>
              <dd>{degrees(data[line].max_backswing_deg)}</dd>
            </div>
          ))}
        </dl>
      </details>
    </div>
  );
}
