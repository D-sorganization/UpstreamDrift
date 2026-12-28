import { useEffect, useState } from 'react';
import { matchedSwingAnimationFrameUrl } from '@/api/matchedSwings';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { warmFrames, type GifClock } from './gifClock';
import { useGifReplay } from './useGifReplay';

type Review = ReturnType<typeof useGifReplay>;
type Controls = { clock: GifClock; review: Review };

/** Keep the same image node when a prefetched frame becomes visible. */
function FrameImage({
  index,
  active,
  url,
  stop,
}: {
  index: number;
  active: boolean;
  url: string;
  stop: () => void;
}) {
  const [state, setState] = useState<'loading' | 'ready' | 'failed'>('loading');
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (active && state === 'failed') stop();
  }, [active, state, stop]);
  return (
    <>
      {active && state === 'loading' && (
        <span className="absolute inset-0 grid place-items-center text-token-muted">
          Loading frame {index + 1}…
        </span>
      )}
      {active && state === 'failed' && (
        <div className="absolute inset-0 grid place-content-center gap-2">
          <span role="alert">Could not display frame {index + 1}.</span>
          <Button
            size="sm"
            onClick={() => {
              setState('loading');
              setAttempt(attempt + 1);
            }}
          >
            Retry frame
          </Button>
        </div>
      )}
      <img
        key={attempt}
        src={url}
        alt={active ? 'matched swing animation frame' : ''}
        hidden={!active}
        className={`h-full w-full object-contain ${state === 'ready' ? '' : 'opacity-0'}`}
        onError={() => setState('failed')}
        onLoad={() => setState('ready')}
      />
    </>
  );
}

function Transport({ clock, review }: Controls) {
  const { frame, playing, seek, resume, restart, speed, changeSpeed } = review;
  const time = clock.starts[frame];
  const { first, last } = review.loop;
  const partial = first !== 0 || last !== clock.count - 1;
  return (
    <>
      <div className="flex justify-between flex-wrap gap-1 tabular-nums">
        <strong>
          Frame {frame + 1} / {clock.count}
        </strong>
        <span className="text-token-muted">
          GIF time · {time} ms / {clock.starts[clock.count]} ms
        </span>
      </div>
      <input
        className="w-full accent-primary"
        type="range"
        aria-label="Animation frame"
        aria-valuetext={`Frame ${frame + 1}, GIF time ${time} milliseconds`}
        min={1}
        max={clock.count}
        value={frame + 1}
        disabled={clock.count === 1}
        onChange={(event) => seek(Number(event.target.value) - 1)}
      />
      {partial && (
        <div className="relative mx-2 -mt-1 h-1 rounded bg-surface-muted">
          <span
            role="img"
            aria-label={`Loop from frame ${first + 1} through frame ${last + 1}`}
            className="absolute h-full rounded bg-primary"
            style={{
              left: `${(100 * first) / (clock.count - 1)}%`,
              width: `${(100 * (last - first)) / (clock.count - 1)}%`,
            }}
          />
        </div>
      )}
      <div className="flex flex-wrap items-center justify-center gap-1">
        <Button
          size="sm"
          variant="secondary"
          aria-label="Previous frame"
          disabled={frame === 0}
          disabledReason="First frame"
          onClick={() => seek(frame - 1)}
        >
          −1
        </Button>
        <Button size="sm" variant={playing ? 'secondary' : 'primary'} onClick={resume}>
          Play
        </Button>
        <Button size="sm" variant={playing ? 'primary' : 'secondary'} onClick={() => seek(frame)}>
          Pause
        </Button>
        <Button
          size="sm"
          variant="secondary"
          aria-label="Next frame"
          disabled={frame === clock.count - 1}
          disabledReason="Last frame"
          onClick={() => seek(frame + 1)}
        >
          +1
        </Button>
        <Button
          size="sm"
          variant="ghost"
          title="Clear loop and play from the beginning"
          onClick={restart}
        >
          Restart
        </Button>
        <Select
          inputSize="sm"
          aria-label="Playback speed"
          value={speed}
          onChange={(event) => changeSpeed(Number(event.target.value))}
        >
          {[0.1, 0.25, 0.5, 1, 1.5, 2].map((rate) => (
            <option value={rate} key={rate}>
              {rate}×
            </option>
          ))}
        </Select>
      </div>
    </>
  );
}

function LoopMarks({ clock, review }: Controls) {
  const { frame, loop, mark } = review;
  const full = loop.first === 0 && loop.last === clock.count - 1;
  const duration = clock.starts[loop.last + 1] - clock.starts[loop.first];
  return (
    <div className="flex flex-wrap items-center justify-between gap-1 border-t border-token-border pt-2">
      <span className="tabular-nums text-token-muted">
        Loop · {loop.first + 1}–{loop.last + 1} · {duration} ms
      </span>
      <div className="flex flex-wrap gap-1">
        <Button
          size="sm"
          variant="secondary"
          disabled={frame >= loop.last}
          disabledReason="Choose a frame before the loop end"
          onClick={() => mark({ ...loop, first: frame })}
        >
          Set start
        </Button>
        <Button
          size="sm"
          variant="secondary"
          disabled={frame <= loop.first}
          disabledReason="Choose a frame after the loop start"
          onClick={() => mark({ ...loop, last: frame })}
        >
          Set end
        </Button>
        <Button
          size="sm"
          variant="ghost"
          disabled={full}
          disabledReason="Already showing the full loop"
          onClick={() => mark({ first: 0, last: clock.count - 1 })}
        >
          Clear loop
        </Button>
      </div>
    </div>
  );
}

/** Frame-accurate GIF review, independent of the candidate marker preview. */
export function GifReview({ clock, runId }: { clock: GifClock; runId: string }) {
  const review = useGifReplay(clock);
  const { frame, loop, playing, seek } = review;
  return (
    <div className="flex w-full min-w-0 flex-col gap-2 text-xs text-token-text">
      <div
        className="relative mx-auto w-full max-h-72 overflow-hidden rounded bg-canvas"
        style={{ aspectRatio: `${clock.width}/${clock.height}` }}
      >
        {warmFrames(frame, loop, playing).map((index) => (
          <FrameImage
            key={index}
            index={index}
            active={index === frame}
            stop={() => seek(frame)}
            url={matchedSwingAnimationFrameUrl(runId, index)}
          />
        ))}
      </div>
      <Transport clock={clock} review={review} />
      {clock.count > 1 && <LoopMarks clock={clock} review={review} />}
    </div>
  );
}
