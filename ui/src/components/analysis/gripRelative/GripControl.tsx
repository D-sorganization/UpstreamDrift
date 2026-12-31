import { useRef, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { GripSession } from './GripSession';

export function GripControl({ recording }: { recording: string }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button
        aria-haspopup="dialog"
        size="sm"
        variant="secondary"
        className="absolute bottom-3 left-1/2 -translate-x-1/2 whitespace-nowrap"
        onClick={() => {
          setOpen(true);
          dialog.current?.showModal();
        }}
      >
        Compare grip and head
      </Button>
      <dialog
        ref={dialog}
        aria-label="Grip and head motion"
        onClose={() => setOpen(false)}
        className="m-auto w-[min(96vw,58rem)] max-w-[96vw] max-h-[96dvh] overflow-auto rounded-xl border border-token-border bg-surface text-token-text p-3 sm:p-5 backdrop:bg-black/70"
      >
        <header className="flex flex-wrap items-center justify-between mb-3 gap-2">
          <h2 className="font-semibold">Grip and head motion</h2>
          <Button size="sm" variant="secondary" onClick={() => dialog.current?.close()}>
            Close
          </Button>
        </header>
        {open && <GripSession key={recording} recording={recording} />}
      </dialog>
    </>
  );
}
