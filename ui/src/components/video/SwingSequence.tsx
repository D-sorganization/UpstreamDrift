import { useRef, useState, type RefObject } from 'react';
import { Button } from '@/components/ui/Button';
import { saveBlob, type BlobDownload } from '@/utils/saveBlob';
import { captureStill, MAX_STILLS, orderStills, playerTime, type Still } from './captureStill';
import { sequenceSheet } from './sequenceSheet';

const fieldStyle = 'w-full rounded border border-token-border bg-canvas p-2 text-sm text-token-text';

interface TileProps {
  frame: Still;
  change: (next: Still) => void;
  remove: () => void;
  jump: () => void;
}

function SequenceTile({ frame, change, remove, jump }: TileProps) {
  const time = playerTime(frame.time);
  return (
    <li className="min-w-0 space-y-2 rounded-lg border border-token-border bg-surface p-3">
      <img
        className="h-44 w-full rounded bg-canvas object-contain"
        alt={'Still at ' + time}
        src={frame.jpeg}
      />
      <div className="flex flex-wrap items-center justify-between gap-1">
        <Button size="sm" variant="secondary" onClick={jump}>
          Go to {time}
        </Button>
        <Button size="sm" variant="ghost" aria-label={'Remove ' + time} onClick={remove}>
          Remove
        </Button>
      </div>
      <input
        className={fieldStyle}
        aria-label={'Position at ' + time}
        maxLength={32}
        placeholder="Position, e.g. Top"
        value={frame.label}
        onChange={(event) => change({ ...frame, label: event.target.value })}
      />
      <textarea
        className={fieldStyle}
        aria-label={'Cue at ' + time}
        maxLength={100}
        rows={2}
        placeholder="One cue for practice"
        value={frame.cue}
        onChange={(event) => change({ ...frame, cue: event.target.value })}
      />
    </li>
  );
}

interface SequenceProps {
  player: RefObject<HTMLVideoElement | null>;
  download?: BlobDownload;
}

/** Mount once under the player, keyed by the local clip URL to isolate notes. */
export function SwingSequence({ player, download = saveBlob }: SequenceProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [frames, setFrames] = useState<Still[]>([]);
  const [removed, setRemoved] = useState<Still | null>(null);
  const [error, setError] = useState('');
  const [title, setTitle] = useState('');
  const [exportError, setExportError] = useState('');

  function capture() {
    try {
      if (!player.current) throw new Error('Load a video first.');
      setFrames(captureStill(player.current, frames));
      setRemoved(null);
      setError('');
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not capture this still.');
    }
  }

  function edit() {
    const video = player.current;
    if (video && !video.paused) video.pause();
    dialog.current?.showModal();
  }

  function jump(time: number) {
    const video = player.current;
    if (!video) return;
    video.pause();
    video.currentTime = time;
    setError('');
    dialog.current?.close();
  }

  function save() {
    try {
      const sheet = sequenceSheet(title, frames);
      download(new Blob([sheet], { type: 'text/html;charset=utf-8' }), 'swing-sequence.html');
      setExportError('');
    } catch {
      setExportError('Could not save the sheet. Check browser download settings and try again.');
    }
  }

  return (
    <div className="border-t border-token-border bg-surface p-2 text-token-text">
      <div className="flex flex-wrap items-center justify-center gap-2">
        <Button
          size="sm"
          onClick={capture}
          disabled={frames.length >= MAX_STILLS}
          disabledReason="Remove a still to add another."
        >
          Save paused still
        </Button>
        <Button size="sm" variant="secondary" onClick={edit}>
          Edit sheet{' '}
          <span aria-live="polite" className="ml-1 tabular-nums">
            ({frames.length}/{MAX_STILLS})
          </span>
        </Button>
      </div>
      {error && (
        <p className="mt-1 text-center text-xs" role="alert">
          {error}
        </p>
      )}
      <dialog
        aria-label="Swing sequence"
        ref={dialog}
        className="m-auto w-full max-w-3xl rounded-xl border border-token-border bg-canvas text-token-text backdrop:bg-black/70"
      >
        <div className="sticky top-0 z-10 flex flex-wrap items-center gap-2 border-b border-token-border bg-surface p-3">
          <h2 className="mr-auto text-sm font-semibold">
            <span className="hidden sm:inline">Swing </span>Sequence
          </h2>
          <Button
            size="sm"
            onClick={save}
            disabled={!frames.length}
            disabledReason="Save a paused still first."
          >
            Download sheet
          </Button>
          <Button size="sm" variant="secondary" onClick={() => dialog.current?.close()}>
            Close
          </Button>
          {removed && (
            <div className="flex w-full flex-wrap items-center justify-between gap-1">
              <span role="status" className="text-xs">
                Removed {playerTime(removed.time)}
              </span>
              <Button
                size="sm"
                variant="secondary"
                onClick={() => {
                  setFrames(orderStills([...frames, removed]));
                  setRemoved(null);
                }}
              >
                Undo removal
              </Button>
            </div>
          )}
        </div>
        <div className="space-y-3 p-4">
          {exportError && <p role="alert">{exportError}</p>}
          <p className="text-sm text-token-muted">
            Pause and save up to eight stills in any order. Player times are approximate. The offline
            HTML sheet includes the images and notes without overlays. Open it to print. Changing clips
            clears this draft.
          </p>
          <label className="block text-sm">
            Sheet title
            <input
              className={fieldStyle}
              placeholder="Practice notes"
              maxLength={60}
              value={title}
              onChange={(event) => setTitle(event.target.value)}
            />
          </label>
          <ol className="grid gap-3 sm:grid-cols-2">
            {frames.map((frame) => (
              <SequenceTile
                key={frame.time}
                frame={frame}
                jump={() => jump(frame.time)}
                remove={() => {
                  setRemoved(frame);
                  setFrames(frames.filter((item) => item !== frame));
                  setError('');
                }}
                change={(next) => setFrames(frames.map((item) => (item === frame ? next : item)))}
              />
            ))}
          </ol>
        </div>
      </dialog>
    </div>
  );
}
