import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import type { useRecording } from './useRecording';

export function RecordedControls({ session }: { session: ReturnType<typeof useRecording> }) {
  const { recording, view, command, rate, choose } = session;
  if (!recording) return null;
  const { status, frame, speed, waiting, error } = view;
  const index = frame?.frame_index ?? 0;
  const count = recording.total_frames;
  const blocked = !frame || waiting;
  const reason = waiting ? 'Waiting for the recording' : 'No recorded samples available';
  return (
    <section className="space-y-2 p-4 text-xs" aria-label="Recording playback">
      <h3 className="font-semibold uppercase tracking-wider text-token-muted">Playback</h3>
      <div className="flex flex-wrap gap-1">
        <Button
          size="sm"
          disabled={blocked || status === 'playing'}
          disabledReason={blocked ? reason : 'Already playing'}
          onClick={() => command('play')}
        >
          Play
        </Button>
        <Button
          size="sm"
          variant="secondary"
          disabled={status !== 'playing' && !waiting}
          disabledReason="Playback is paused"
          onClick={() => command('pause')}
        >
          Pause
        </Button>
        <Button
          size="sm"
          variant="secondary"
          disabled={!frame}
          disabledReason={reason}
          onClick={() => command('stop')}
        >
          Stop
        </Button>
      </div>
      {frame && (
        <>
          <div className="flex flex-wrap justify-between gap-1 tabular-nums">
            <span>
              Frame {index} of {count - 1}
            </span>
            <span>{(frame.timestamp * 1000).toFixed(2)} ms</span>
          </div>
          <input
            type="range"
            min={0}
            max={count - 1}
            value={index}
            data-testid="playback-seek"
            aria-label="Recording frame"
            className="h-8 w-full"
            onChange={(e) => command('seek', e.target.valueAsNumber)}
          />
          <div className="flex flex-wrap items-center gap-2">
            <Button
              size="sm"
              variant="secondary"
              aria-label="Previous recording sample"
              disabled={index === 0 || waiting}
              disabledReason={waiting ? reason : 'First sample'}
              onClick={() => command('seek', index - 1)}
            >
              −1
            </Button>
            <Button
              size="sm"
              variant="secondary"
              aria-label="Next recording sample"
              disabled={index === count - 1 || waiting}
              disabledReason={waiting ? reason : 'Last sample'}
              onClick={() => command('seek', index + 1)}
            >
              +1
            </Button>
            <Select
              aria-label="Recording speed"
              value={speed}
              onChange={(e) => rate(Number(e.target.value))}
            >
              {[0.125, 0.25, 0.5, 1].map((n) => (
                <option value={n} key={n}>
                  {n}×
                </option>
              ))}
            </Select>
          </div>
          <p className="text-token-muted">
            {recording.frame_rate} Hz · {status} · zero-based
          </p>
        </>
      )}
      {waiting && <p role="status">Loading frame…</p>}
      {error && <p role="alert">{error}</p>}
      <Button size="sm" variant="secondary" onClick={() => choose(null)}>
        Return to source
      </Button>
    </section>
  );
}
