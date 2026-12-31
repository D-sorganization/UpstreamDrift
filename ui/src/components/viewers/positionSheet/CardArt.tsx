import { CARD_WIDTH, PHASES, type Card, type Side } from "./positions";

export type SheetCard = {
  phase: number;
  card: Card | null;
  links: [number, number][];
  side: Side;
};

function timeLabel(ms: number) {
  if (!Number.isFinite(ms)) return "Time unavailable";
  const value = Number(ms.toFixed(3));
  return String(value).replace("-", "−") + " ms";
}

export function CardArt({ phase, card, links, side }: SheetCard) {
  const title = PHASES[phase - 1];
  const lines = title.startsWith("Shaft Horizontal ")
    ? ["Shaft Horizontal", title.slice("Shaft Horizontal ".length)]
    : [title];
  const ink = phase === 7 ? "#93480f" : "#07695f";
  const across = (point: Card["points"][number]) =>
    side.flip ? CARD_WIDTH - point[side.axis] : point[side.axis];
  return (
    <g fontFamily="system-ui, sans-serif" fill="#153448">
      <rect x={1} y={1} width={226} height={254} rx={12} fill={card ? "#f2f8fa" : "#f9fafb"}
        stroke={card ? "#9db5be" : "#d4dee3"} />
      <text x={12} y={25} fontSize={17} fontWeight="700" fill={ink}>P{phase}</text>
      {lines.map((line, i) => (
        <text key={line} x={55} y={lines.length === 1 ? 27 : 20 + i * 17}
          fontSize={13} fontWeight="600">{line}</text>
      ))}
      {!card ? <text x={114} y={135} fontSize={15} textAnchor="middle" fill="#536675">
        Unmarked
      </text> : <>
        <path d="M10 188H218" stroke="#bbced6" />
        {links.map(([parent, child]) => {
          const a = card.points[parent];
          const b = card.points[child];
          return <line key={child} x1={across(a)} y1={a[1]} x2={across(b)} y2={b[1]}
            stroke={ink} strokeWidth={3.5} strokeLinecap="round" />;
        })}
        {card.points.map((point, i) => (
          <circle key={i} cx={across(point)} cy={point[1]} r={3.5}
            stroke="white" strokeWidth={1} fill="#123146" />
        ))}
        <text x={12} y={213} fontSize={14} fontWeight="600">
          Frame {card.frame + 1} · {timeLabel(card.ms)}
        </text>
        <text x={12} y={236} fontSize={13} fill={ink}>
          {card.offset === null ? "P7 unmarked" :
            (card.offset > 0 ? "+" : "") + timeLabel(card.offset) + " from P7"}
        </text>
      </>}
    </g>
  );
}
