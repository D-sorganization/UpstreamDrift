import { useState, type RefObject } from 'react';
import { Button } from '@/components/ui/Button';
import { returnToPlayer } from './playerTime';

interface Props {
  player: RefObject<HTMLVideoElement | null>;
  source: string;
  label: string;
  read: () => number | null;
  close: () => void;
  disabled?: boolean;
}

export function UsePosition({ player, source, label, read, close, disabled }: Props) {
  const [error, report] = useState('');
  function apply() {
    try {
      returnToPlayer(player.current, source, read());
    } catch (cause) {
      report(cause instanceof Error ? cause.message : 'Unable to return to the player.');
      return;
    }
    close();
  }
  return (
    <div>
      <Button
        size="sm"
        onClick={apply}
        disabled={disabled}
        disabledReason="Pause and wait for the preview to settle"
      >
        {label}
      </Button>
      {error && (
        <p className="mt-1 text-sm" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}
