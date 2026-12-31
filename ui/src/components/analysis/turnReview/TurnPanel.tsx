import { useId, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { TurnInspector } from './TurnInspector';
import type { useRunReceipt } from './useRunReceipt';

/** Opt-in, run-local view that shares the result drawer's receipt request. */
export function TurnPanel({ receipt }: { receipt: ReturnType<typeof useRunReceipt> }) {
  const [open, setOpen] = useState(false);
  const id = useId();
  const { receiptJson, receiptError, pending, load } = receipt;
  function toggle() {
    if (!open && !receiptJson && !pending) void load();
    setOpen(!open);
  }
  return (
    <section
      aria-label="Turn review"
      className="rounded-lg border border-token-border bg-surface p-3 text-sm text-token-text"
    >
      <div className="flex flex-wrap justify-between items-center gap-2">
        <h3 className="font-semibold">Pelvis and upper body</h3>
        <Button size="sm" variant="secondary" aria-expanded={open} aria-controls={id} onClick={toggle}>
          {open ? 'Hide turn angles' : 'Review turn angles'}
        </Button>
      </div>
      <div id={id} hidden={!open} className="mt-3">
        {open && pending && <p role="status">Loading turn measurements…</p>}
        {open && receiptError && (
          <p role="alert" className="wrap-anywhere">
            {receiptError}{' '}
            <Button size="sm" onClick={() => void load()}>
              Retry
            </Button>
          </p>
        )}
        {open && receiptJson && <TurnInspector receipt={receiptJson.receipt} />}
      </div>
    </section>
  );
}
