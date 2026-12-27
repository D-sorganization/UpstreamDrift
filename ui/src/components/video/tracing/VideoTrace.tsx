import { UsePosition } from '../UsePosition';
import { useState, type RefObject } from 'react';
import { nativeDialogRef } from '@/utils/nativeDialogRef';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { saveBlob, type BlobDownload } from '@/utils/saveBlob';
import {
  TRACKS,
  MAX_MARKS,
  GAP_MS,
  markAt,
  removeMark,
  traceCsv,
  undo,
  type Draft,
  type Track,
} from './motion';
import { TraceSurface } from './TraceSurface';
import { useTracePlayer, type TracePlayer } from './useTracePlayer';

interface Props {
  source: string;
  player: RefObject<HTMLVideoElement | null>;
  close: () => void;
  download?: BlobDownload;
}

function Playback({ state: s }: { state: TracePlayer }) {
  const [step, setStep] = useState(33);
  const unavailable = s.invalid || !s.duration;
  return (
    <div className="space-y-2">
      <div className="flex items-center gap-2">
        <input
          type="range"
          min={0}
          max={s.duration}
          step={1}
          aria-label="Trace time in milliseconds"
          value={s.ms}
          disabled={unavailable}
          onChange={(e) => s.seek(e.target.valueAsNumber)}
          className="h-8 w-full min-w-0"
        />
        <span className="shrink-0 tabular-nums">{(s.ms / 1000).toFixed(3)} s</span>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Button
          size="sm"
          disabled={unavailable}
          disabledReason="Waiting for a playable video"
          onClick={() => void s.toggle()}
        >
          {s.playing ? 'Pause' : 'Play'}
        </Button>
        <Select
          inputSize="sm"
          aria-label="Replay speed"
          value={s.speed}
          onChange={(e) => s.rate(Number(e.target.value))}
        >
          {[0.125, 0.25, 0.5, 1].map((v) => (
            <option key={v} value={v}>
              {v}×
            </option>
          ))}
        </Select>
        <Button
          size="sm"
          variant="secondary"
          disabled={unavailable || s.ms === 0}
          disabledReason="At the start"
          onClick={() => s.seek(s.ms - step)}
        >
          Step back
        </Button>
        <Select
          inputSize="sm"
          aria-label="Step interval"
          value={step}
          onChange={(e) => setStep(Number(e.target.value))}
        >
          {[1, 4, 8, 16, 33, 50, 100].map((v) => (
            <option key={v} value={v}>
              {v} ms
            </option>
          ))}
        </Select>
        <Button
          size="sm"
          variant="secondary"
          disabled={unavailable || s.ms >= s.duration}
          disabledReason="At the end"
          onClick={() => s.seek(s.ms + step)}
        >
          Step forward
        </Button>
      </div>
    </div>
  );
}

function MarkActions({
  state,
  draft,
  track,
  disabled,
  download,
}: {
  state: TracePlayer;
  draft: Draft;
  track: Track;
  disabled: boolean;
  download: BlobDownload;
}) {
  const { ms, seek, update } = state;
  const marks = draft.marks.filter((m) => m.track === track);
  const current = disabled ? null : markAt(draft, track, ms);
  const next = marks.find((m) => m.ms > ms);
  const before = marks.filter((m) => m.ms < ms);
  const previous = before[before.length - 1];
  return (
    <>
      <div className="rounded-lg border border-token-border bg-canvas p-3 text-sm tabular-nums">
        <div className="flex flex-wrap justify-between gap-2">
          <strong>
            {TRACKS[track]} · {marks.length}
          </strong>
          <span>
            {current ? Math.round(current.x) + ', ' + Math.round(current.y) + ' px' : '—'}
          </span>
        </div>
        <p className="mt-1 text-xs text-token-muted">
          {disabled
            ? 'Pause before placing a mark.'
            : current
              ? 'Mark again here to correct this position.'
              : 'Tap a point in the image. Arrow keys move the cursor. Shift steps one pixel. Enter places a mark.'}
        </p>
      </div>
      <div className="flex flex-wrap gap-2">
        <Button
          size="sm"
          variant="secondary"
          disabled={!previous || state.invalid}
          disabledReason="No earlier mark"
          onClick={() => seek(previous.ms)}
        >
          Previous mark
        </Button>
        <Button
          size="sm"
          variant="secondary"
          disabled={!next || state.invalid}
          disabledReason="No later mark"
          onClick={() => next && seek(next.ms)}
        >
          Next mark
        </Button>
        <Button
          size="sm"
          variant="secondary"
          disabled={!current}
          disabledReason="Visit a paused mark first"
          onClick={() => update(removeMark(draft, track, ms))}
        >
          Remove mark
        </Button>
        <Button
          size="sm"
          variant="secondary"
          disabled={disabled || !draft.past.length}
          disabledReason="Pause after an edit"
          onClick={() => update(undo(draft))}
        >
          Undo
        </Button>
      </div>
      {draft.marks.length === MAX_MARKS && (
        <p role="status">Point limit reached. Remove a mark to add another.</p>
      )}
      <Button
        size="sm"
        disabled={!draft.marks.length}
        disabledReason="Place a mark to export"
        onClick={() =>
          download(
            new Blob([traceCsv(draft)], { type: 'text/csv;charset=utf-8' }),
            'swing-traces.csv',
          )
        }
      >
        Export CSV
      </Button>
    </>
  );
}

type WorkspaceProps = Props & { initial?: Draft | null; save?: (value: Draft | null) => void };
export function VideoTrace({
  source,
  player,
  download = saveBlob,
  initial = null,
  save,
  close,
}: WorkspaceProps) {
  const { bind, events, ...state } = useTracePlayer(player, initial);
  const { draft, playing, seeking, invalid, error } = state;
  const [track, choose] = useState<Track>('club');
  const [span, setSpan] = useState(500);
  const [solo, setSolo] = useState(false);
  const [dots, setDots] = useState(false);
  const disabled = playing || seeking || invalid;
  function finish() {
    save?.(draft);
    close();
  }
  return (
    <dialog
      ref={nativeDialogRef}
      aria-label="Motion tracing"
      onCancel={finish}
      className="m-auto max-h-[96dvh] w-[min(96vw,75rem)] overflow-y-auto rounded-xl border border-token-border bg-surface p-3 text-sm text-token-text backdrop:bg-black/80 sm:p-5"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-1">
        <h2 className="text-lg font-semibold">Motion tracing</h2>
        <Button size="sm" variant="secondary" onClick={finish}>
          Close tracing
        </Button>
      </div>
      <div className="grid min-w-0 gap-4 lg:grid-cols-[minmax(0,1fr)_18rem]">
        <div className="min-w-0">
          <div className="relative h-[min(43dvh,26rem)] w-full bg-canvas lg:h-[min(61dvh,40rem)]">
            <video
              ref={bind}
              {...events}
              aria-label="Trace preview"
              src={source}
              muted
              playsInline
              preload="auto"
              className="absolute inset-0 h-full w-full object-contain"
            />
            {draft && (
              <TraceSurface
                key={draft.width + 'x' + draft.height + track}
                player={state}
                draft={draft}
                track={track}
                span={span}
                solo={solo}
                dots={dots}
                disabled={disabled}
              />
            )}
          </div>
          <Playback state={state} />
          <UsePosition
            player={player}
            source={source}
            read={state.pausedSeconds}
            disabled={disabled}
            label="Use this position"
            close={finish}
          />
          {error && <p role="alert">{error}</p>}
        </div>
        <div className="min-w-0 space-y-3">
          <div className="flex flex-wrap gap-3">
            <label className="flex-1">
              Trace point
              <Select
                aria-label="Trace point"
                className="mt-1 w-full"
                value={track}
                onChange={(e) => choose(e.target.value as Track)}
              >
                {Object.entries(TRACKS).map(([key, label]) => (
                  <option value={key} key={key}>
                    {label}
                  </option>
                ))}
              </Select>
            </label>
            <label className="flex-1">
              History
              <Select
                aria-label="Trace history"
                className="mt-1 w-full"
                value={String(span)}
                onChange={(e) => setSpan(Number(e.target.value))}
              >
                {[100, 250, 500, 1000].map((v) => (
                  <option value={v} key={v}>
                    {v} ms
                  </option>
                ))}
                <option value="Infinity">All past</option>
              </Select>
            </label>
          </div>
          <div className="flex flex-wrap gap-x-3 text-xs">
            <label className="flex min-h-11 items-center gap-2">
              <input type="checkbox" checked={dots} onChange={(e) => setDots(e.target.checked)} />{' '}
              Points only
            </label>
            <label className="flex min-h-11 items-center gap-2">
              <input type="checkbox" checked={solo} onChange={(e) => setSolo(e.target.checked)} />{' '}
              Selected track only
            </label>
          </div>
          {draft && (
            <MarkActions
              state={state}
              draft={draft}
              track={track}
              download={download}
              disabled={disabled}
            />
          )}
          <p className="text-xs text-token-muted">
            Manual points use video pixels and player time. A step can show the same frame. Lines
            stop across gaps over {GAP_MS} ms. Use a fixed camera.
          </p>
          <p className="text-xs text-token-muted">
            Export all points before changing clips or leaving the page. Changing the video
            resolution clears the marks.
          </p>
        </div>
      </div>
    </dialog>
  );
}

/** The controls drawer may unmount between visits. Keep the draft with the player. */
export function TraceButton({ open }: { open: () => void }) {
  return (
    <Button size="sm" variant="secondary" aria-haspopup="dialog" className="w-full" onClick={open}>
      Trace motion
    </Button>
  );
}

export function TraceWorkspace({ open, ...props }: Props & { open: boolean }) {
  const [initial, save] = useState<Draft | null>(null);
  return open ? <VideoTrace {...props} initial={initial} save={save} /> : null;
}
