import { nativeDialogRef } from '@/utils/nativeDialogRef';
import { Button } from '@/components/ui/Button';
import { VideoPair } from './VideoPair';
import { useLocalVideo } from './useLocalVideo';

export function VideoReviewDialog({ primary, close }: { primary: string; close: () => void }) {
  const [reference, choose] = useLocalVideo();
  return (
    <dialog
      aria-label="Compare Videos"
      ref={nativeDialogRef}
      onCancel={(e) => {
        // Dismissing the file picker also bubbles a cancel event from its input.
        if (e.target === e.currentTarget) close();
      }}
      className="m-auto max-h-[95dvh] w-[min(96vw,78rem)] space-y-4 overflow-y-auto rounded-xl border border-token-border bg-canvas p-3 text-token-text backdrop:bg-black/80 sm:p-5"
    >
      <header className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-lg font-semibold">Compare Videos</h2>
        <Button variant="secondary" onClick={close}>
          Close Review
        </Button>
      </header>
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <label className="flex min-w-0 flex-wrap items-center gap-2">
          Reference Clip
          <input
            type="file"
            accept="video/*"
            className="min-w-0 max-w-full file:mr-2 file:min-h-11 file:rounded file:bg-primary file:text-white file:px-3"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) choose(file);
            }}
          />
        </label>
        <p className="text-token-muted">
          The reference stays on this device. Both clips play muted during review.
        </p>
      </div>
      {reference && <VideoPair key={reference} primary={primary} reference={reference} />}
    </dialog>
  );
}
