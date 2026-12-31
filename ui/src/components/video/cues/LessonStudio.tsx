import { useEffect, useState, type RefObject } from 'react';
import { createPortal } from 'react-dom';
import { nativeDialogRef } from '@/utils/nativeDialogRef';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { saveBlob, type BlobDownload } from '@/utils/saveBlob';
import { CueEditor } from './CueEditor';
import { LessonFiles } from './LessonFiles';
import { interval, mark, maxCues, move, type Cue } from './lesson';
import { useExcerpt } from './useExcerpt';

export interface LessonProps {
  open: boolean;
  source: string;
  player: RefObject<HTMLVideoElement | null>;
  file: Blob;
  close: () => void;
  onApply: (time: number) => void;
  download?: BlobDownload;
}
export interface Lesson {
  cues: Cue[];
  index: number;
}
const empty: Lesson = { cues: [], index: 0 };

function Preview({
  clock,
  source,
  initial,
  add,
  apply,
  lesson,
}: {
  clock: ReturnType<typeof useExcerpt>;
  source: string;
  initial: number;
  add: () => void;
  apply: () => void;
  lesson: Lesson;
}) {
  const { player, mode, duration, time } = clock;
  const full = lesson.cues.length >= maxCues;
  const running = mode !== 'paused';
  return (
    <div className="min-w-0 space-y-2">
      <video
        muted
        playsInline
        ref={player}
        src={source}
        aria-label="Lesson preview"
        className="h-[28dvh] w-full rounded-lg bg-black object-contain md:h-[min(55dvh,34rem)]"
        onLoadedMetadata={() => clock.ready(initial)}
        onError={clock.fail}
        onTimeUpdate={(e) => clock.setTime(e.currentTarget.currentTime)}
        onEnded={() => {
          if (mode !== 'looping') clock.pause();
        }}
      />
      {duration > 0 && lesson.cues.length > 0 && (
        <div
          role="img"
          aria-label="Cue positions on video clock"
          className="relative mx-2 h-2 rounded bg-token-border"
        >
          {lesson.cues.map(({ start, end }, i) => (
            <span
              key={i}
              data-active={i === lesson.index}
              className={
                i === lesson.index
                  ? 'absolute inset-y-0 z-10 min-w-1 rounded bg-primary'
                  : 'absolute inset-y-0 min-w-1 rounded bg-token-muted'
              }
              style={{
                left: (start * 100) / duration + '%',
                width: (((end ?? start) - start) * 100) / duration + '%',
              }}
            />
          ))}
        </div>
      )}
      <div className="flex items-center gap-2">
        <input
          type="range"
          min={0}
          max={duration}
          step="any"
          aria-label="Lesson time in seconds"
          aria-valuetext={time.toFixed(3) + ' seconds'}
          value={time}
          disabled={!duration}
          className="h-8 w-full min-w-0"
          onChange={(e) => clock.seek(e.target.valueAsNumber)}
        />
        <span className="whitespace-nowrap text-sm tabular-nums">{time.toFixed(3)} s</span>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Button
          size="sm"
          disabled={!duration}
          disabledReason="Waiting for video"
          variant="secondary"
          onClick={() => (running ? clock.pause() : clock.play())}
        >
          {running ? 'Pause' : 'Play'}
        </Button>
        <Select
          aria-label="Lesson speed"
          defaultValue="1"
          onChange={(e) => {
            if (player.current) player.current.playbackRate = Number(e.target.value);
          }}
        >
          {[0.125, 0.25, 0.5, 1].map((rate) => (
            <option key={rate} value={rate}>
              {rate}×
            </option>
          ))}
        </Select>
        <Button
          size="sm"
          disabled={!duration || full}
          disabledReason={full ? 'Lesson holds 40 cues' : 'Waiting for video'}
          onClick={add}
        >
          Add cue
        </Button>
        <Button
          size="sm"
          disabled={!duration}
          disabledReason="Waiting for video"
          variant="secondary"
          onClick={apply}
        >
          Use this position
        </Button>
      </div>
      <p className="text-xs text-token-muted">
        {mode === 'looping' ? 'Repeating cue. ' : ''}Times use the video clock. Use this position
        returns the main player to the preview time.
      </p>
      {clock.error && <p role="alert">{clock.error}</p>}
    </div>
  );
}

function Editor({
  source,
  player,
  file,
  close,
  onApply,
  download = saveBlob,
  lesson,
  update,
}: LessonProps & { lesson: Lesson; update: (l: Lesson) => void }) {
  const clock = useExcerpt();
  const [removed, backup] = useState<Lesson | null>(null);
  const [message, report] = useState('');
  const { cues, index } = lesson;
  const cue = cues[index];
  useEffect(() => {
    player.current?.pause();
  }, [player]);
  function save(list: Cue[], at: number) {
    report('');
    backup(null);
    update({ cues: list, index: at });
  }
  function edit(next: Cue) {
    save(
      cues.map((c, i) => (i === index ? next : c)),
      index,
    );
  }
  function markTime(edge: 'start' | 'end' | 'still') {
    clock.pause();
    try {
      edit(mark(cue, edge, clock.player.current!.currentTime, clock.duration));
    } catch (e) {
      report(e instanceof Error ? e.message : 'Choose a valid interval.');
    }
  }
  function select(list: Cue[], at: number) {
    clock.seek(list[at].start);
    save(list, at);
  }
  function add() {
    clock.pause();
    const start = clock.player.current!.currentTime;
    save(
      [
        ...cues,
        { title: 'Position ' + (cues.length + 1), start, end: null, observation: '', practice: '' },
      ],
      cues.length,
    );
  }
  function remove() {
    clock.pause();
    save(
      cues.filter((_, i) => i !== index),
      Math.max(0, index - 1),
    );
    backup(lesson);
  }
  function apply() {
    try {
      onApply(clock.player.current!.currentTime);
    } catch (cause) {
      report(cause instanceof Error ? cause.message : 'Unable to return to the player.');
      return;
    }
    close();
  }
  // The page hides whichever controls panel is not in use at this width. Keep the dialog outside.
  return createPortal(
    <dialog
      ref={nativeDialogRef}
      aria-label="Lesson cues"
      onCancel={(e) => {
        // Dismissing the file picker also bubbles a cancel event from its input.
        if (e.target === e.currentTarget) close();
      }}
      className="m-auto max-h-[96dvh] w-[min(96vw,72rem)] overflow-y-auto rounded-xl border border-token-border bg-surface p-3 text-token-text backdrop:bg-black/80 sm:p-5"
    >
      <header className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-lg font-semibold">Lesson cues</h2>
        <Button variant="secondary" size="sm" onClick={close}>
          Close lesson
        </Button>
      </header>
      <div className="grid min-w-0 gap-4 md:grid-cols-[minmax(0,1fr)_minmax(18rem,39%)]">
        <div className="min-w-0 self-start md:sticky md:top-0">
          <Preview
            source={source}
            clock={clock}
            initial={player.current?.currentTime ?? 0}
            lesson={lesson}
            add={add}
            apply={apply}
          />
        </div>
        <div className="min-w-0 space-y-3">
          {message && (
            <p role="alert" className="text-sm">
              {message}
            </p>
          )}
          {removed && (
            <Button
              variant="secondary"
              size="sm"
              onClick={() => select(removed.cues, removed.index)}
            >
              Undo removal
            </Button>
          )}
          {cue ? (
            <>
              <label className="block text-xs">
                Teaching order
                <Select
                  className="mt-1 w-full"
                  aria-label="Teaching order"
                  value={index}
                  onChange={(e) => select(cues, Number(e.target.value))}
                >
                  {cues.map((c, i) => (
                    <option value={i} key={i}>
                      {i + 1}. {c.title || 'Position'} · {interval(c)}
                    </option>
                  ))}
                </Select>
              </label>
              <CueEditor
                cue={cue}
                set={edit}
                mark={markTime}
                seek={clock.seek}
                loop={() => clock.play(cue.start, cue.end)}
              />
              <div className="flex flex-wrap gap-1">
                <Button
                  size="sm"
                  variant="secondary"
                  disabled={!index}
                  disabledReason="Already first"
                  onClick={() => select(move(cues, index, index - 1), index - 1)}
                >
                  Move earlier
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  disabled={index === cues.length - 1}
                  disabledReason="Already last"
                  onClick={() => select(move(cues, index, index + 1), index + 1)}
                >
                  Move later
                </Button>
                <Button size="sm" variant="ghost" onClick={remove}>
                  Remove cue
                </Button>
              </div>
            </>
          ) : (
            <p className="text-sm">
              Pause at a position and add a cue. To repeat a passage, scrub to a later time and
              choose End here.
            </p>
          )}
          <LessonFiles
            file={file}
            duration={clock.duration}
            cues={cues}
            replace={(list) => select(list, 0)}
            download={download}
          />
        </div>
      </div>
    </dialog>,
    document.body,
  );
}

/** Keep a standalone notebook unless the host shares one across responsive controls. */
export function LessonStudio({
  notebook,
  ...props
}: LessonProps & { notebook?: { lesson: Lesson; update: (value: Lesson) => void } }) {
  const [lesson, update] = useState<Lesson>(empty);
  return props.open ? <Editor {...props} {...(notebook ?? { lesson, update })} /> : null;
}
