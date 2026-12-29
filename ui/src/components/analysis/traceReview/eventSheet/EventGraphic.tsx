import { forwardRef } from 'react';
import { fraction, type Sheet } from './model';

const INK = '#123349';
const REFERENCE = '#006f78';
const PLAYER = '#a54716';
const LEFT = 290;
const RIGHT = 594;
const STEP = 74;

function short(raw: string, limit: number) {
  const safe = raw.replace(/[\p{Cc}\p{Cs}\u202a-\u202e\u2066-\u2069\ufffe\uffff]/gu, ' ');
  const glyphs = Array.from(safe);
  return glyphs.length > limit ? glyphs.slice(0, limit - 1).join('') + '…' : safe;
}

function number(n: number | null, sign = false) {
  if (n === null) return 'Gap';
  return (sign && n > 0 ? '+' : '') + String(Number(n.toPrecision(5)));
}

function Pair({ sheet, row, index }: {
  sheet: Sheet;
  row: Sheet['rows'][number];
  index: number;
}) {
  const { a, b, event, difference } = row;
  const x = (value: number) => LEFT + (RIGHT - LEFT) * fraction(value, sheet);
  const same = a.value !== null && a.value === b.value;
  return (
    <g transform={`translate(0 ${178 + index * STEP})`} fontSize={16}>
      <rect x={16} y={0} width={1008} height={STEP - 4} rx={7}
        fill={index % 2 ? '#f2f6f7' : '#e8f1f2'} />
      <text x={32} y={28} fontWeight="700">{short(event, 15)}</text>
      <text x={32} y={51} fontSize={13}>Event {index + 1}</text>
      <path d={`M${LEFT} 35H${RIGHT}`} stroke="#93aeb9" strokeWidth={2} />
      {a.value !== null && b.value !== null &&
        <line x1={x(a.value)} y1={35} x2={x(b.value)} y2={35} stroke={INK} strokeWidth={4} />}
      {a.value !== null &&
        <circle cx={x(a.value)} cy={35} r={same ? 12 : 8} fill={REFERENCE} stroke="white" strokeWidth={2} />}
      {b.value !== null &&
        <path transform={`translate(${x(b.value)} 35)`} d="M0 -9L9 0L0 9L-9 0Z"
          fill={PLAYER} stroke="white" strokeWidth={2} />}
      {[a, b].map((reading, i) => (
        <g key={i} textAnchor="end" transform={`translate(${737 + i * 138} 0)`}>
          <text y={28} fontWeight="700" fill={i ? PLAYER : REFERENCE}>{number(reading.value)}</text>
          <text y={51} fontSize={13}>{number(reading.ms, true)} ms</text>
        </g>
      ))}
      <text x={1008} y={41} fontWeight="700" textAnchor="end">
        {difference === null ? '—' : number(difference, true)}
      </text>
    </g>
  );
}

export const EventGraphic = forwardRef<SVGSVGElement, { sheet: Sheet }>(
  function EventGraphic({ sheet }, ref) {
    const { anchor, domain, label, unit, rows } = sheet;
    const footer = 178 + STEP * rows.length;
    const height = footer + 85;
    return (
      <svg ref={ref} viewBox={`0 0 1040 ${height}`} width={1040} height={height}
        className="block h-auto w-full" role="img" aria-label={short(label, 40) + ' event comparison'}
        fontFamily="system-ui, sans-serif" fill={INK} fontSize={15} style={{ fontVariantNumeric: 'tabular-nums' }}>
        <rect width={1040} height={height} fill="white" />
        <rect width={1040} height={100} fill={INK} />
        <text x={32} y={32} fill="#94ebe1" fontWeight="700" letterSpacing={2}>
          SWING REVIEW  /  RECORDED EVENTS
        </text>
        <text x={32} y={74} fill="white" fontSize={24} fontWeight="700">
          {short(label, 31)} · {short(unit === '1' ? 'Unitless' : unit, 9)}
        </text>
        <text x={32} y={130} fontWeight="700">Event on A</text>
        <text x={32} y={157}>In reference order</text>
        <text x={(LEFT + RIGHT) / 2} y={130} textAnchor="middle" fontWeight="700">
          {domain ? 'Shared reading scale' : 'No measured values'}
        </text>
        {domain && (domain.min === domain.max
          ? <text x={(LEFT + RIGHT) / 2} y={157} textAnchor="middle">{number(domain.min)}</text>
          : <>
            <text x={LEFT} y={157} textAnchor="middle">{number(domain.min)}</text>
            <text x={RIGHT} y={157} textAnchor="middle">{number(domain.max)}</text>
          </>)}
        <g textAnchor="end" fontWeight="700">
          <text x={737} y={130} fill={REFERENCE}>● A</text>
          <text x={875} y={130} fill={PLAYER}>◆ B</text>
          <text x={1008} y={130}>B − A</text>
        </g>
        <g textAnchor="end" fontSize={14}>
          <text x={737} y={157}>Reference</text>
          <text x={875} y={157}>Player</text>
          <text x={1008} y={157}>Difference</text>
        </g>
        {rows.map((row, i) => <Pair key={row.event} row={row} index={i} sheet={sheet} />)}
        <text x={32} y={footer + 30} fontWeight="700">
          Each clock starts at {short(anchor, 25)} · Frame {short(sheet.frame, 15)}
        </text>
        <text x={32} y={footer + 58} fontSize={14}>
          Signed times in ms from each marked event origin. A dash indicates no finite difference. Check event definitions and calibration.
        </text>
      </svg>
    );
  },
);
