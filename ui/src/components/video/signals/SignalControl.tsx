import { useRef, useState, type RefObject } from 'react';
import { Button } from '@/components/ui/Button';
import { SignalSession } from './SignalSession';

/** Keep the session while the same clip is loaded. Allocate a decoder only on first open. */
export function SignalControl({
  source,
  player,
  onApply,
}: {
  source: string;
  onApply: (time: number) => void;
  player: RefObject<HTMLVideoElement | null>;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [initial, start] = useState<number>();
  const [open, show] = useState(false);
  function apply(time: number) {
    onApply(time);
    dialog.current?.close();
  }
  return (
    <>
      <Button
        size="sm"
        variant="secondary"
        aria-haspopup="dialog"
        onClick={() => {
          player.current?.pause();
          start(player.current?.currentTime ?? 0);
          show(true);
          dialog.current?.showModal();
        }}
      >
        Link measurements
      </Button>
      <dialog
        ref={dialog}
        aria-label="Linked measurements"
        onClose={() => show(false)}
        className="m-auto max-h-[96dvh] w-[min(96vw,70rem)] max-w-[96vw] overflow-y-auto rounded-xl border border-token-border bg-surface p-3 text-left text-token-text backdrop:bg-black/70 sm:p-5"
      >
        <header className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-lg font-semibold">Linked measurements</h2>
          <Button
            aria-label="Close measurements"
            size="sm"
            variant="secondary"
            onClick={() => dialog.current?.close()}
          >
            Close
          </Button>
        </header>
        {initial !== undefined && (
          <SignalSession source={source} initial={initial} open={open} onApply={apply} />
        )}
      </dialog>
    </>
  );
}
