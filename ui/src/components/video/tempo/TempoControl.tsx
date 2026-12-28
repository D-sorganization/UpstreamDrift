import { useEffect, useMemo, useRef, useState, type RefObject } from 'react';
import { createPortal } from 'react-dom';
import { Button } from '@/components/ui/Button';
import { Input } from '@/components/ui/Input';
import { Select } from '@/components/ui/Select';
import { nativeDialogRef } from '@/utils/nativeDialogRef';
import { saveBlob, type BlobDownload } from '@/utils/saveBlob';
import { byteLimit, clubs, cohort, modes, parseLibrary, type Marks } from './tempo';
import { TempoChart } from './TempoChart';
import type { Phase, TempoStudy, Times } from './useTempoStudy';

interface Props {
  source: string;
  player: RefObject<HTMLVideoElement | null>;
  /** Held by the page so the marks survive the controls drawer. */
  study: TempoStudy;
  save?: BlobDownload;
}

const phases = ['address', 'top', 'contact'] as const satisfies readonly Phase[];

function currentMarks(times: Times, rate: number, duration: number): Marks | undefined {
  const { address, top, contact } = times;
  if (address === undefined || top === undefined || contact === undefined) return;
  if (address >= top || top >= contact || contact > duration || !rate) return;
  return { address, top, contact, step: 1 / rate };
}

function Session({ source, player, study, save = saveBlob }: Props) {
  const video = useRef<HTMLVideoElement>(null);
  const request = useRef(0);
  const [open, setOpen] = useState(false);
  const [duration, setDuration] = useState(0);
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState(false);
  const [time, setTime] = useState(0);
  const { times, fps, club: chosenClub, timing, library, owner, clip, change } = study;
  const [problem, setProblem] = useState('');
  const [loading, setLoading] = useState(false);
  useEffect(() => {
    const counter = request;
    return () => {
      counter.current++;
    };
  }, []);

  const rate = Number(fps) >= 1 && Number(fps) <= 2000 ? Number(fps) : 0;
  const club = clubs.find((item) => item === chosenClub);
  const mode = modes.find((item) => item === timing);
  const active = currentMarks(times, rate, duration);
  const group = useMemo(
    () => (library && club && mode ? cohort(library, club, mode) : null),
    [library, club, mode],
  );

  async function load(file?: File) {
    const token = ++request.current;
    change({ library: null });
    setProblem('');
    setLoading(!!file);
    if (!file) return;
    try {
      if (file.size > byteLimit) throw new Error('Choose a timing file up to 2 MB.');
      const raw = await file.text();
      if (token === request.current) change({ library: parseLibrary(raw) });
    } catch (error) {
      if (token === request.current)
        setProblem(error instanceof Error ? error.message : 'Cannot read the library.');
    } finally {
      if (token === request.current) setLoading(false);
    }
  }

  function download() {
    if (!active || !club || !mode) return;
    const row = { player: owner.trim(), source: clip.trim(), club, mode, ...active };
    try {
      const one = parseLibrary(
        JSON.stringify({ schema: 'tempo-library/1', title: 'Lesson marks', rows: [row] }),
      );
      save(
        new Blob([JSON.stringify(one, null, 2)], { type: 'application/json' }),
        'tempo-marks.json',
      );
      setProblem('');
    } catch {
      setProblem('Check the player and video labels before saving.');
    }
  }

  function observe(node: HTMLVideoElement) {
    setReady(
      node.paused && !node.seeking && node.readyState >= 2 && Number.isFinite(node.currentTime),
    );
    setTime(node.currentTime);
  }

  function seek(seconds: number) {
    const node = video.current;
    if (!node || !duration || !Number.isFinite(seconds)) return;
    node.pause();
    setReady(false);
    node.currentTime = Math.max(0, Math.min(duration, seconds));
    observe(node);
  }

  /** Step from the player, not from the last rendered time, so repeated presses add up. */
  function step(direction: 1 | -1) {
    if (rate && video.current) seek(video.current.currentTime + direction / rate);
  }

  function mark(phase: Phase) {
    const node = video.current;
    if (!node || !ready || node.seeking || !node.paused || node.readyState < 2) return;
    const t = node.currentTime;
    if (Number.isFinite(t) && t >= 0 && t <= duration)
      change((old) => ({ times: { ...old.times, [phase]: t } }));
  }

  function start() {
    player.current?.pause();
    setTime(player.current?.currentTime ?? 0);
    setReady(false);
    setFailed(false);
    setOpen(true);
  }

  return (
    <>
      <Button
        variant="secondary"
        size="sm"
        className="w-full"
        aria-haspopup="dialog"
        onClick={start}
      >
        Compare tempo
      </Button>
      {/* The page hides whichever controls panel is not in use at this width. Keep the dialog outside. */}
      {open && createPortal(
        <dialog
          ref={nativeDialogRef}
          aria-label="Compare tempo"
          onCancel={(e) => {
            // Dismissing the file picker also bubbles a cancel event from its input.
            if (e.target !== e.currentTarget) return;
            e.preventDefault();
            setOpen(false);
          }}
          className="m-auto max-h-[94dvh] w-[94vw] max-w-5xl overflow-y-auto rounded-2xl border border-token-border bg-surface text-token-text backdrop:bg-black/70"
        >
          <div className="sticky top-0 z-10 flex flex-wrap items-center justify-between gap-2 border-b border-token-border bg-surface p-3">
            <h2 className="text-lg font-semibold">Compare tempo</h2>
            <Button variant="secondary" size="sm" onClick={() => setOpen(false)}>
              Close tempo
            </Button>
          </div>
          <div className="grid gap-5 p-3 text-sm sm:p-5 lg:grid-cols-[1.1fr_1fr]">
            <div className="min-w-0 space-y-3">
              <video
                aria-label="Tempo clip"
                ref={video}
                src={source}
                muted
                playsInline
                controls
                className="max-h-[38dvh] w-full rounded-lg bg-black object-contain"
                onLoadedMetadata={(e) => {
                  const node = e.currentTarget;
                  if (!Number.isFinite(node.duration) || node.duration <= 0) {
                    setFailed(true);
                    return;
                  }
                  setDuration(node.duration);
                  if (time > 0) node.currentTime = Math.min(node.duration, time);
                }}
                onLoadedData={(e) => observe(e.currentTarget)}
                onSeeked={(e) => observe(e.currentTarget)}
                onPause={(e) => observe(e.currentTarget)}
                onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
                onSeeking={() => setReady(false)}
                onPlay={() => setReady(false)}
                onError={() => {
                  setReady(false);
                  setFailed(true);
                }}
              />
              {failed && <p role="alert">This clip has no usable media clock.</p>}
              <div className="flex flex-wrap items-end gap-2">
                <label className="min-w-0">
                  File fps
                  <Input
                    className="mt-1 block w-24"
                    type="number"
                    min="1"
                    max="2000"
                    step="any"
                    placeholder="Rate"
                    value={fps}
                    onChange={(e) => change({ fps: e.target.value })}
                  />
                </label>
                <Button
                  size="sm"
                  variant="secondary"
                  disabled={!duration || !rate || failed}
                  disabledReason="Load a clip and set its file rate."
                  onClick={() => step(-1)}
                >
                  −1 step
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  disabled={!duration || !rate || failed}
                  disabledReason="Load a clip and set its file rate."
                  onClick={() => step(1)}
                >
                  +1 step
                </Button>
                <span className="py-2 tabular-nums">{time.toFixed(4)} s</span>
              </div>
              <p className="text-xs text-token-muted">
                Pause on each event. Use the file rate for nominal steps. A media-time seek can land
                between captured frames.
              </p>
              <div className="grid gap-2 sm:grid-cols-3">
                {phases.map((phase) => (
                  <div
                    key={phase}
                    className="flex flex-wrap items-center gap-1 sm:flex-col sm:items-stretch"
                  >
                    <Button
                      size="sm"
                      disabled={!ready || failed}
                      disabledReason="Pause the clip and wait for a frame."
                      onClick={() => mark(phase)}
                    >
                      Mark {phase}
                    </Button>
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={times[phase] === undefined || failed}
                      disabledReason="Mark a time on a loaded clip first."
                      aria-label={'Go to ' + phase}
                      onClick={() => {
                        const value = times[phase];
                        if (value !== undefined) seek(value);
                      }}
                    >
                      {times[phase] === undefined ? 'Unmarked' : times[phase].toFixed(4) + ' s'}
                    </Button>
                  </div>
                ))}
              </div>
              <p className="text-xs text-token-muted">
                Address is just before takeaway. Top is the reversal of club direction. Contact is
                the closest visible frame to ball contact.
              </p>
              {phases.every((p) => times[p] !== undefined) && !active && (
                <p role="alert">
                  {!rate
                    ? 'Enter a file rate from 1 to 2,000 fps.'
                    : 'Check the event order. Address must precede top, then contact.'}
                </p>
              )}
              <label className="block">
                Club
                <Select
                  className="mt-1 block w-full"
                  value={chosenClub}
                  onChange={(e) => change({ club: e.target.value })}
                >
                  <option value="">Choose club</option>
                  {clubs.map((x) => (
                    <option key={x} value={x}>
                      {x}
                    </option>
                  ))}
                </Select>
              </label>
              <label className="block">
                Playback timing
                <Select
                  className="mt-1 block w-full"
                  value={timing}
                  onChange={(e) => change({ timing: e.target.value })}
                >
                  <option value="">Unknown or variable</option>
                  <option value="real-time">Real time</option>
                  <option value="uniform-slow">Constant slow motion</option>
                </Select>
              </label>
              <div className="flex flex-wrap gap-2">
                <Button variant="secondary" size="sm" onClick={() => change({ times: {} })}>
                  Clear marks
                </Button>
                <Button
                  size="sm"
                  disabled={!active || !club || !mode || failed}
                  disabledReason="Mark all three events and select the file rate, club and playback timing."
                  onClick={download}
                >
                  Export marks
                </Button>
              </div>
              <details>
                <summary className="touch-target cursor-pointer">Export labels</summary>
                <p className="my-2 text-xs text-token-muted">
                  Reuse a player label across trials. Give each source video its own label. Exports
                  contain only this observation.
                </p>
                <label>
                  Player
                  <Input
                    className="mb-2 block w-full"
                    maxLength={100}
                    value={owner}
                    onChange={(e) => change({ owner: e.target.value })}
                  />
                </label>
                <label>
                  Source video
                  <Input
                    className="block w-full"
                    maxLength={100}
                    value={clip}
                    onChange={(e) => change({ clip: e.target.value })}
                  />
                </label>
              </details>
            </div>
            <div className="min-w-0 space-y-3">
              {active && mode && !failed ? (
                <TempoChart marks={active} duration={duration} group={group} />
              ) : (
                <p className="rounded-lg bg-canvas p-4">
                  Mark all three events and confirm constant playback timing to see a ratio. Speed
                  ramps change the split.
                </p>
              )}
              <label className="block">
                Load timing library
                <input
                  type="file"
                  accept=".json,application/json"
                  className="mt-2 block w-full max-w-full text-sm"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    e.target.value = '';
                    if (file) void load(file);
                  }}
                />
              </label>
              {loading && <p role="status">Reading timings…</p>}
              {problem && <p role="alert">{problem}</p>}
              {library && (
                <>
                  <h3 className="break-words font-semibold">{library.title}</h3>
                  {mode && club && !group && (
                    <p>No matching observations for this club and timing.</p>
                  )}
                  {(!mode || !club) && <p>Choose the club and timing to match observations.</p>}
                  <Button size="sm" variant="secondary" onClick={() => void load()}>
                    Remove library
                  </Button>
                </>
              )}
              <p className="text-xs text-token-muted">
                Use a local tempo-library/1 JSON file. The reference takes the median per video
                within each player, then per player, then across players. A reference describes this
                group only.
              </p>
            </div>
          </div>
        </dialog>,
        document.body,
      )}
    </>
  );
}

export function TempoControl(props: Props) {
  return <Session key={props.source} {...props} />;
}
