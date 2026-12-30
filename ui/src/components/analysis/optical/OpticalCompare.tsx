import { lazy, Suspense, useRef, useState } from 'react';
import { Button } from '@/components/ui/Button';

const Editor = lazy(() => import('./OpticalLab').then((module) => ({ default: module.OpticalLab })));

/** Single dialog outside the responsive drawers. Closing unmounts both files and the playback clock. */
export function OpticalCompare() {
  const dialog = useRef<HTMLDialogElement>(null);
  const [open, setOpen] = useState(false);
  return (
    <div className="border-t border-token-border bg-surface p-2 text-center">
      <Button
        size="sm"
        variant="secondary"
        onClick={() => {
          setOpen(true);
          dialog.current?.showModal();
        }}
      >
        Compare optical swings
      </Button>
      <dialog
        ref={dialog}
        aria-label="Compare optical swings"
        onClose={() => setOpen(false)}
        className="m-auto w-full max-w-6xl rounded-xl border border-token-border bg-canvas text-left text-token-text backdrop:bg-black/70"
      >
        <div className="sticky top-0 z-10 flex flex-wrap items-center justify-between gap-2 border-b border-token-border bg-surface px-4 py-2">
          <h2 className="font-semibold">Optical comparison</h2>
          <Button
            aria-label="Close comparison"
            size="sm"
            variant="secondary"
            onClick={() => dialog.current?.close()}
          >
            Close
          </Button>
        </div>
        <div className="p-3 sm:p-5">
          {open && (
            <Suspense fallback={<p>Loading comparison…</p>}>
              <Editor />
            </Suspense>
          )}
          <p className="mt-3 text-xs text-token-muted">Closing clears both selections.</p>
        </div>
      </dialog>
    </div>
  );
}
