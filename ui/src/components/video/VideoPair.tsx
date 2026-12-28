import { useEffect, useRef, useState, type RefObject } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { reviewClock, type MarkedClip } from './reviewClock';
import { pairTransport, type Position } from './pairTransport';

type Movie = RefObject<HTMLVideoElement | null>;
type Clock = ReturnType<typeof reviewClock>;
const ms = (s: number) => `${Math.round(1000 * s)} ms`;
const speeds = [0.25, 0.5, 0.75, 1];

function LinkedControls({
  player,
  reference,
  clock,
  edit,
}: {
  player: Movie;
  reference: Movie;
  clock: Clock;
  edit: () => void;
}) {
  const transport = useRef<ReturnType<typeof pairTransport> | null>(null);
  const [position, update] = useState<Position>({ offset: 0, playing: false });
  const [speed, setSpeed] = useState(0.5);

  useEffect(() => {
    const a = player.current;
    const b = reference.current;
    if (!a || !b) return;
    const pair = pairTransport(a, b, clock, update);
    transport.current = pair;
    function onVisibility() {
      if (document.hidden) pair.pause();
    }
    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      document.removeEventListener('visibilitychange', onVisibility);
      pair.stop();
      a.playbackRate = b.playbackRate = 1;
      transport.current = null;
    };
  }, [clock, player, reference]);

  const { offset, playing, error } = position;
  const seek = (s: number) => transport.current?.seek(s);
  return (
    <div className="space-y-2 rounded-lg bg-surface p-3">
      <div className="flex flex-wrap items-baseline justify-between gap-1">
        <strong>Time From Marks</strong>
        <span className="text-lg font-semibold text-[var(--sidekick-color-info)]">
          {offset > 0 ? '+' : ''}
          {ms(offset)}
        </span>
      </div>
      <div className="relative">
        <div
          className="pointer-events-none absolute top-1 h-8 w-px bg-token-text"
          style={{ left: `${(100 * -clock.first) / (clock.last - clock.first)}%` }}
        />
        <input
          aria-label="Time From Marks"
          type="range"
          className="block h-10 w-full accent-[var(--sidekick-color-focus)]"
          min={clock.first}
          max={clock.last}
          step="any"
          value={offset}
          aria-valuetext={ms(offset)}
          onChange={(e) => seek(Number(e.target.value))}
        />
      </div>
      <div className="flex justify-between text-xs text-token-muted">
        <span>{ms(clock.first)}</span>
        <span>{ms(clock.last)}</span>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Button
          onClick={() => (playing ? transport.current?.pause() : void transport.current?.play(speed))}
        >
          {playing ? 'Pause Both' : 'Play Both'}
        </Button>
        <label className="flex items-center gap-1">
          Review Speed
          <Select disabled={playing} value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
            {speeds.map((rate) => (
              <option key={rate} value={rate}>
                {rate}×
              </option>
            ))}
          </Select>
        </label>
        <Button variant="secondary" onClick={() => seek(offset - 0.005)}>
          −5 ms
        </Button>
        <Button variant="secondary" onClick={() => seek(0)}>
          To Marks
        </Button>
        <Button variant="secondary" onClick={() => seek(offset + 0.005)}>
          +5 ms
        </Button>
        <Button variant="ghost" onClick={edit}>
          Edit Marks
        </Button>
      </div>
      {error && <p role="alert">{error}</p>}
      <p className="text-xs text-token-muted">
        Manual alignment. Video decoding and frame rate limit precision. Pause to compare the closest
        available images.
      </p>
    </div>
  );
}

function nudgeMedia(el: HTMLVideoElement, duration: number, step: number) {
  el.pause();
  el.currentTime = Math.max(0, Math.min(duration, el.currentTime + step));
  return el.currentTime;
}

/** Decoded media presentation times can differ from the requested seek time. */
function FrameTime({ video }: { video: Movie }) {
  const [time, setTime] = useState<number | null>(null);
  useEffect(() => {
    const el = video.current;
    if (!el?.requestVideoFrameCallback) return;
    let live = true;
    const frame: VideoFrameRequestCallback = (_, metadata) => {
      if (!live) return;
      setTime(metadata.mediaTime);
      handle = el.requestVideoFrameCallback(frame);
    };
    let handle = el.requestVideoFrameCallback(frame);
    return () => {
      live = false;
      el.cancelVideoFrameCallback?.(handle);
    };
  }, [video]);
  return time === null ? null : <span>Frame · {time.toFixed(3)} s</span>;
}

function Clip({
  name,
  id,
  src,
  video,
  linked,
  mark,
  onMark,
  onFailure,
}: {
  name: string;
  id: string;
  src: string;
  video: Movie;
  linked: boolean;
  mark: MarkedClip | null;
  onMark: (value: MarkedClip | null) => void;
  onFailure: () => void;
}) {
  const [duration, setDuration] = useState(0);
  const [time, setTime] = useState(0);
  const [failed, setFailed] = useState(false);
  function fail() {
    setDuration(0);
    setFailed(true);
    onMark(null);
    onFailure();
  }
  function nudge(step: number) {
    const el = video.current;
    if (!el) return;
    setTime(nudgeMedia(el, duration, step));
  }
  function capture() {
    const el = video.current;
    if (!el) return;
    el.pause();
    onMark({ duration, mark: el.currentTime });
  }
  return (
    <div className="min-w-0 space-y-2">
      <div className="flex flex-col justify-between gap-1 text-xs md:flex-row md:text-sm">
        <strong>
          {id} · {name}
        </strong>
        <span>{time.toFixed(3)} s</span>
      </div>
      <video
        ref={video}
        src={src}
        aria-label={name}
        muted
        playsInline
        controls={!linked}
        className={`block w-full rounded-lg bg-black object-contain ${linked ? 'h-[clamp(125px,24vh,300px)] md:h-[clamp(140px,34vh,480px)]' : 'h-[clamp(140px,34vh,480px)]'}`}
        onLoadedMetadata={(e) => {
          const t = e.currentTarget.duration;
          if (!Number.isFinite(t) || t <= 0) fail();
          else {
            setDuration(t);
            setFailed(false);
          }
        }}
        onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
        onError={fail}
      />
      {failed && <p role="alert">Cannot decode {name}. Choose another video.</p>}
      {!linked && (
        <div className="flex flex-wrap gap-1">
          <Button
            variant="secondary"
            disabled={!duration}
            aria-label={`Move ${id} Earlier by 5 ms`}
            onClick={() => nudge(-0.005)}
          >
            −5 ms
          </Button>
          <Button disabled={!duration} onClick={capture}>
            Mark {id}
          </Button>
          <Button
            variant="secondary"
            disabled={!duration}
            aria-label={`Move ${id} Later by 5 ms`}
            onClick={() => nudge(0.005)}
          >
            +5 ms
          </Button>
        </div>
      )}
      <p className="flex flex-wrap justify-between gap-x-2 text-xs text-token-muted">
        <FrameTime video={video} />
        {mark ? `Mark ${id} · ${mark.mark.toFixed(3)} s` : 'No Mark Selected'}
      </p>
    </div>
  );
}

/** Local review, remounted by the caller whenever either source changes. */
export function VideoPair({ primary, reference }: { primary: string; reference: string }) {
  const a = useRef<HTMLVideoElement>(null);
  const b = useRef<HTMLVideoElement>(null);
  const [left, setLeft] = useState<MarkedClip | null>(null);
  const [right, setRight] = useState<MarkedClip | null>(null);
  const [clock, setClock] = useState<Clock | null>(null);
  const [error, setError] = useState('');
  function link() {
    if (!left || !right || !a.current || !b.current) return;
    try {
      const next = reviewClock(left, right);
      a.current.pause();
      b.current.pause();
      a.current.currentTime = left.mark;
      b.current.currentTime = right.mark;
      setClock(next);
      setError('');
    } catch (cause) {
      setError(cause instanceof RangeError ? cause.message : 'Unable to seek these videos.');
    }
  }
  const unlink = () => setClock(null);
  return (
    <section aria-label="Linked Video Review" className="space-y-3 text-sm text-token-text tabular-nums">
      <div className={clock ? 'grid grid-cols-2 gap-2' : 'grid grid-cols-1 gap-3 md:grid-cols-2'}>
        <Clip
          id="A"
          name="Player Video"
          src={primary}
          video={a}
          linked={!!clock}
          mark={left}
          onMark={setLeft}
          onFailure={unlink}
        />
        <Clip
          id="B"
          name="Reference Video"
          src={reference}
          video={b}
          linked={!!clock}
          mark={right}
          onMark={setRight}
          onFailure={unlink}
        />
      </div>
      {clock ? (
        <LinkedControls clock={clock} player={a} reference={b} edit={unlink} />
      ) : (
        <div className="space-y-2">
          <p>
            Find the same moment in each video, such as the top of the backswing. Mark each clip and link
            the two timelines.
          </p>
          <Button onClick={link} disabled={!left || !right}>
            Link Videos
          </Button>
          {error && <p role="alert">{error}</p>}
        </div>
      )}
    </section>
  );
}
