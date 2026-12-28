import { useEffect, useState } from 'react';
import { ClipPicker } from '@/components/analysis/traceReview/ClipPicker';
import type { Clip } from '@/components/analysis/traceReview/traceSamples';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { PinEditor } from './PinEditor';
import { useSignalPlayer } from './useSignalPlayer';

type SessionProps = {
  open?: boolean;
  source: string;
  initial: number;
  onApply: (s: number) => void;
};

export function SignalSession({ open = true, source, initial, onApply }: SessionProps) {
  const player = useSignalPlayer(initial);
  const [clip, load] = useState<Clip | null>(null);
  const [version, bump] = useState(0);
  const [generation, replace] = useState(0);
  const { time, duration, ref, seek } = player;
  useEffect(() => {
    if (!open) ref.current?.pause();
  }, [ref, open]);
  return (
    <div className="grid min-w-0 gap-4 text-sm wrap-anywhere md:grid-cols-2">
      <div className="min-w-0 space-y-2">
        <video
          ref={ref}
          muted
          playsInline
          src={source}
          aria-label="Signal preview"
          aria-busy={player.pending}
          onLoadedMetadata={player.ready}
          onError={player.fail}
          className="h-[22dvh] w-full rounded-lg bg-black object-contain aria-busy:opacity-50 md:h-[min(48dvh,34rem)]"
        />
        <div className="flex items-center justify-between gap-2 tabular-nums">
          <span>Video {time.toFixed(4)} s</span>
          <span className="text-xs text-token-muted">
            {player.pending
              ? 'Seeking…'
              : player.presented !== undefined
                ? 'Frame ' + player.presented.toFixed(4) + ' s'
                : 'Requested time'}
          </span>
        </div>
        <input
          aria-label="Video position"
          className="h-7 w-full"
          type="range"
          min={0}
          max={duration}
          step="any"
          disabled={!duration}
          value={time}
          onChange={(e) => seek(e.target.valueAsNumber)}
        />
        <div className="flex flex-wrap items-center gap-2">
          <Button
            size="sm"
            onClick={player.toggle}
            disabled={!duration}
            disabledReason="Load a video first"
          >
            {player.running ? 'Pause' : 'Play'}
          </Button>
          <Select
            inputSize="sm"
            aria-label="Film speed"
            defaultValue="1"
            onChange={(e) => {
              if (ref.current) ref.current.playbackRate = +e.target.value;
            }}
          >
            {[0.125, 0.25, 0.5, 1].map((rate) => (
              <option value={rate} key={rate}>
                {rate}×
              </option>
            ))}
          </Select>
          <Button
            size="sm"
            variant="secondary"
            disabled={!duration}
            disabledReason="Load a video first"
            onClick={() => {
              seek(time);
              onApply(time);
            }}
          >
            Use position
          </Button>
        </div>
        {player.error && <p role="alert">{player.error}</p>}
      </div>
      <div className="order-last min-w-0 space-y-2 md:order-none md:col-start-1 md:row-start-2">
        <div className="flex items-end gap-2">
          <ClipPicker
            key={version}
            label="GolfMetrics JSON"
            onLoad={(input) => {
              load(input);
              replace((n) => n + 1);
            }}
          />
          {clip && (
            <Button
              size="sm"
              variant="secondary"
              onClick={() => {
                load(null);
                bump((n) => n + 1);
              }}
            >
              Remove
            </Button>
          )}
        </div>
        {clip && (
          <p className="text-xs text-token-muted">
            {clip.source} · {clip.calibration} · {clip.world} · {clip.convention}
          </p>
        )}
      </div>
      <div className="min-w-0 md:col-start-2 md:row-span-2 md:row-start-1">
        {!clip ? (
          <div className="space-y-3 rounded-xl border border-token-border p-4">
            <h3 className="text-lg font-semibold">Connect a measurement</h3>
            <p>
              Choose a local GolfMetrics export for this same swing, with named events and scalar
              measurements. The files stay on this device.
            </p>
            <p>
              Align one moment or mark an interval. Select a peak on the chart to see what happened
              on film.
            </p>
          </div>
        ) : !clip.events.size ? (
          <p role="alert">The recording needs a named event.</p>
        ) : !clip.channels.size ? (
          <p role="alert">The recording needs a scalar measurement.</p>
        ) : (
          duration > 0 && (
            <PinEditor key={generation} clip={clip} time={time} duration={duration} seek={seek} />
          )
        )}
      </div>
    </div>
  );
}
