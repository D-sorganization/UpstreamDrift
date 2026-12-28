import { useRef, useState } from 'react';
import type { SwingReportViewResponse } from '@/api/swingReport';
import { Button } from '@/components/ui';
import type { BlobDownload } from '@/utils/saveBlob';
import { choiceKeys, choiceSizeLimit, decodeChoices, encodeChoices, previewChoices } from './plotChoiceFile';

interface Props {
  view: SwingReportViewResponse;
  selected: string[];
  busy: boolean;
  download: BlobDownload;
  apply: (ids: string[]) => void;
}

const invalid = 'Choose a valid version 1 plot choices file up to 4 KiB.';

export function PlotChoices({ view, selected, busy, download, apply }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const reviewButton = useRef<HTMLButtonElement>(null);
  const [preview, setPreview] = useState<ReturnType<typeof previewChoices> | null>(null);
  const [error, setError] = useState('');
  const [reading, setReading] = useState(false);
  const keys = choiceKeys(view);
  if (!keys) return null;
  const file = encodeChoices(keys, selected);

  function review(source?: File) {
    if (!source || !keys || reading) return;
    setPreview(null);
    setError('');
    if (source.size > choiceSizeLimit) return setError(invalid);
    setReading(true);
    const reader = new FileReader();
    reader.onload = () => {
      try {
        if (!reader.result || typeof reader.result === 'string') throw new TypeError();
        setPreview(previewChoices(keys, decodeChoices(reader.result)));
      } catch {
        setError(invalid);
      }
    };
    reader.onerror = () => setError('Could not read this file.');
    reader.onloadend = () => setReading(false);
    reader.readAsArrayBuffer(source);
  }

  function closePreview() {
    setPreview(null);
    // Cancel and Apply both remove the button that was pressed.
    reviewButton.current?.focus();
  }

  return (
    // Stay enabled while reading. Disabling the pressed button drops focus.
    <fieldset disabled={busy} className="min-w-0 space-y-2 rounded-lg border border-token-border p-3 text-sm">
      <legend className="px-1 font-semibold">Reuse Plot Choices</legend>
      <p className="text-token-muted">Save plot IDs only. Review a local file before changing this selection.</p>
      <div className="flex flex-wrap gap-2">
        <Button
          variant="secondary" disabled={!file}
          disabledReason="Choose one or more supported plots"
          onClick={() => file && download(file, 'plot-choices.json')}
        >
          Save Plot Choices
        </Button>
        <Button ref={reviewButton} variant="secondary" onClick={() => input.current?.click()}>Review Plot Choices</Button>
        <input
          aria-label="Review Plot Choices" hidden ref={input} type="file" accept=".json,application/json"
          onChange={(event) => {
            const source = event.target.files?.[0];
            event.target.value = '';
            review(source);
          }}
        />
      </div>
      {reading && <p role="status">Reading choices…</p>}
      {error && <p role="alert">{error}</p>}
      {/* Always mounted. A live region added with its text may not be announced. */}
      <div data-testid="plot-choices-preview" aria-live="polite">
        {preview?.available.length ? <p>Available — {preview.available.join(', ')}</p> : null}
        {preview?.missing.length ? <p>Unavailable here — {preview.missing.join(', ')}</p> : null}
      </div>
      {preview && (
        <div className="flex flex-wrap gap-2">
          <Button variant="secondary" onClick={closePreview}>Cancel</Button>
          {preview.ids.length > 0 && (
            <Button onClick={() => { apply(preview.ids); closePreview(); }}>Apply Choices</Button>
          )}
        </div>
      )}
    </fieldset>
  );
}
