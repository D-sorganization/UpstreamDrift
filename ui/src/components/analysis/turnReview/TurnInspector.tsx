import { useState } from 'react';
import { isRecord, ResponseValidationError } from '@/api/schemas';
import { Button } from '@/components/ui/Button';
import { TurnProjection } from './TurnProjection';
import { labels, parseTurnBlock, type TurnEvent, type UpperLine } from './turns';

const events = { address: 'Address', top: 'Top', impact: 'Impact estimate' };

function Choices<Key extends string>({
  title,
  options,
  value,
  change,
}: {
  title: string;
  options: Record<Key, string>;
  value: Key;
  change: (key: Key) => void;
}) {
  return (
    <div role="group" aria-label={title} className="flex gap-1 flex-wrap">
      {(Object.keys(options) as Key[]).map((key) => (
        <Button
          key={key}
          size="sm"
          variant={value === key ? 'primary' : 'secondary'}
          aria-pressed={value === key}
          onClick={() => change(key)}
        >
          {options[key]}
        </Button>
      ))}
    </div>
  );
}

/** Draw measured events only. No inferred intermediate poses between receipt samples. */
export function TurnInspector({ receipt }: { receipt: unknown }) {
  const [event, setEvent] = useState<TurnEvent>('top');
  const [upper, setUpper] = useState<UpperLine>('upper_trunk');
  const raw = isRecord(receipt) ? receipt.turn : null;
  let block;
  try {
    block = parseTurnBlock(raw);
  } catch (error) {
    if (!(error instanceof ResponseValidationError)) throw error;
    const reason =
      isRecord(raw) && raw.schema === 'turn_block/v1' && typeof raw.unavailable_reason === 'string'
        ? raw.unavailable_reason
        : 'This receipt has no usable turn measurements.';
    return <p className="wrap-anywhere">Turn angles unavailable. {reason}</p>;
  }
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap justify-between items-center gap-2">
        <Choices title="Event" options={events} value={event} change={setEvent} />
        <Choices title="Upper line" options={labels} value={upper} change={setUpper} />
      </div>
      <p className="text-xs text-token-muted">
        Capture time · {block.event_times_s[event].toFixed(3)} s · Viewed from above. Clockwise turn from
        address is positive.
      </p>
      <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,15rem),1fr))] gap-3">
        <TurnProjection name="Capture markers" data={block.markers} event={event} upper={upper} />
        <TurnProjection name="Model reconstruction" data={block.model} event={event} upper={upper} />
      </div>
      <p className="text-xs text-token-muted">
        Separation = {labels[upper].toLowerCase()} turn minus pelvis turn.{' '}
        {upper === 'shoulder_girdle' ? 'The shoulder line includes shoulder movement. ' : ''}Each line
        starts at zero at address. Marker placements and model points can differ. Coverage and fills
        refer to the entire recording.
      </p>
      {isRecord(receipt) && typeof receipt.qualification === 'string' && (
        <p className="text-xs wrap-anywhere">{receipt.qualification}</p>
      )}
    </div>
  );
}
