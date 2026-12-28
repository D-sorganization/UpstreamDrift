import { useEffect, useRef, useState, type RefObject } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import type { Mark } from '../marks';
import type { Size, Point } from '../geometry';
import { startCapture, type Session } from './capture';
import { limit, type Strip } from './strip';
import { StripView } from './StripView';

type Props = { videoRef: RefObject<HTMLVideoElement | null>; image: Size; marks: Mark[] };
function point([x, y]: Point) {
  return '(' + Number(x.toFixed(1)) + ', ' + Number(y.toFixed(1)) + ')';
}

/** Parent keys the panel by the guide revision. An edit never reuses a strip. */
export function LineMotion({ videoRef, image, marks }: Props) {
  const lines = marks.flatMap((m, i) => (m.tool === 'Line' ? [i] : []));
  const [line, choose] = useState(lines[0]);
  const [strip, show] = useState<Strip | null>(null);
  const [error, fail] = useState('');
  const [running, setRunning] = useState(false);
  const session = useRef<Session | null>(null);
  const generation = useRef(0);
  useEffect(
    () => () => {
      generation.current++;
      session.current?.dispose();
    },
    [],
  );
  if (!lines.length) return null;
  const points = marks[line].points;
  function capture() {
    if (session.current) {
      session.current.stop();
      return;
    }
    const player = videoRef.current;
    if (!player) return;
    fail('');
    setRunning(true);
    const run = ++generation.current;
    function finish(result: Strip | null, message: string) {
      if (run !== generation.current) return;
      generation.current++;
      session.current = null;
      setRunning(false);
      fail(!result && strip ? message + ' Previous strip retained.' : message);
      if (result) show(result);
    }
    try {
      session.current = startCapture(player, image, points, {
        done: (result) => finish(result, ''),
        error: (message) => finish(null, message),
      });
    } catch (cause) {
      finish(null, cause instanceof Error ? cause.message : 'Cannot start capture.');
    }
  }
  function seek(seconds: number) {
    const player = videoRef.current;
    if (!player) return;
    try {
      player.pause();
      player.currentTime = seconds;
      player.scrollIntoView?.({ block: 'nearest' });
      fail('');
    } catch {
      fail('Cannot seek to this picture.');
    }
  }
  return (
    <details
      onToggle={(e) => {
        if (!e.currentTarget.open) session.current?.stop();
      }}
      className="border-t border-token-border pt-2 wrap-anywhere"
    >
      <summary className="min-h-11 cursor-pointer font-semibold">Line Motion</summary>
      <div className="space-y-2">
        <p>
          Use a fixed camera. Pause just before a glove or shaft crosses the line. Capture starts
          playback. A successful pass replaces the previous strip.
        </p>
        <label className="flex flex-wrap items-center gap-2">
          Sample Along
          <Select
            disabled={running}
            className="min-w-0 max-w-full"
            value={line}
            onChange={(e) => {
              show(null);
              fail('');
              choose(Number(e.target.value));
            }}
          >
            {lines.map((i) => (
              <option key={i} value={i}>
                Line {i + 1}
              </option>
            ))}
          </Select>
        </label>
        <p className="text-xs">
          First {point(points[0])} → second {point(points[1])} · image px
        </p>
        <Button className="max-w-full whitespace-normal" onClick={capture}>
          {running ? 'Stop and Review' : 'Capture Playback'}
        </Button>
        {running && <p role="status">Sampling up to {limit} pictures. Pause or stop to review.</p>}
        {error && <p role="alert">{error}</p>}
        {!running && strip && (
          <StripView
            strip={strip}
            seek={seek}
            clear={() => {
              show(null);
              fail('');
            }}
          />
        )}
        <p className="text-xs text-token-muted">
          Camera motion and lighting also change this view. It cannot measure speed or identify
          impact. Hiding or editing guides clears the strip.
        </p>
      </div>
    </details>
  );
}
