import { UsePosition } from '../UsePosition';
import { useEffect, useRef, useState, type RefObject } from 'react';
import { nativeDialogRef } from '@/utils/nativeDialogRef';
import { Button } from '@/components/ui/Button';
import { saveBlob, type BlobDownload } from '@/utils/saveBlob';
import {
  capture,
  compare,
  delta,
  lesson,
  measure,
  surface,
  wipePosition,
  type Exposure,
  type Mode,
} from './comparison';

type Slot = 'A' | 'B';
interface Props {
  open: boolean;
  source: string;
  player: RefObject<HTMLVideoElement | null>;
  close: () => void;
  download?: BlobDownload;
}
interface PickerProps {
  slot: Slot;
  source: string;
  start?: number;
  player: Props['player'];
  pin: (image: Exposure) => void;
  cancel?: () => void;
}

function Picker({ slot, source, start, pin, cancel, player: original }: PickerProps) {
  const player = useRef<HTMLVideoElement>(null);
  const [duration, setDuration] = useState(0);
  const [time, setTime] = useState(0);
  const [settled, setSettled] = useState(false);
  const [message, setMessage] = useState('');
  function update() {
    const v = player.current;
    if (!v) return;
    setTime(v.currentTime);
    setSettled(v.paused && !v.seeking && v.readyState >= 2 && !v.error);
  }
  function seek(t: number) {
    const v = player.current;
    if (!v || !Number.isFinite(v.duration)) return;
    v.pause();
    v.currentTime = Math.max(0, Math.min(v.duration, t));
    setMessage('');
    update();
  }
  function take() {
    const v = player.current;
    if (!v) return;
    try {
      pin(capture(v));
    } catch (err) {
      setMessage(err instanceof Error ? err.message : 'Capture failed.');
    }
  }
  const ms = Math.round(time * 1000);
  return (
    <div className="space-y-3">
      <p>Pause at position {slot}. Use the slider or nudge the player in 10 ms steps.</p>
      <video
        aria-label="Choose a position"
        className="w-full rounded-lg bg-canvas object-contain h-[min(46dvh,29rem)]"
        ref={player}
        muted
        playsInline
        controls
        src={source}
        onLoadedMetadata={(e) => {
          const d = e.currentTarget.duration;
          if (Number.isFinite(d) && d > 0) {
            setDuration(d);
            const t = start ?? original.current?.currentTime ?? 0;
            if (t > 0) seek(t);
          }
        }}
        onLoadedData={update}
        onSeeked={update}
        onPause={update}
        onPlay={update}
        onTimeUpdate={update}
        onSeeking={() => setSettled(false)}
        onError={() => {
          setSettled(false);
          setMessage('Cannot decode this clip. Choose another video.');
        }}
      />
      <div className="flex gap-3 items-center">
        <input
          aria-label="Position time in milliseconds"
          className="h-9 min-w-0 w-full"
          type="range"
          min={0}
          step={1}
          max={Math.round(duration * 1000)}
          disabled={!duration}
          value={ms}
          onChange={(e) => seek(e.target.valueAsNumber / 1000)}
        />
        <span className="tabular-nums whitespace-nowrap">{time.toFixed(3)} s</span>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        {[-10, 10].map((d) => (
          <Button
            key={d}
            size="sm"
            variant="secondary"
            disabled={!duration}
            disabledReason="Waiting for a seekable video"
            onClick={() => seek(time + d / 1000)}
          >
            {d < 0 ? '−10 ms' : '+10 ms'}
          </Button>
        ))}
        <Button
          size="sm"
          disabled={!settled}
          disabledReason="Pause and wait for the seek to finish"
          onClick={take}
        >
          Pin {slot}
        </Button>
        {cancel && (
          <Button size="sm" variant="ghost" onClick={cancel}>
            Cancel edit
          </Button>
        )}
      </div>
      {message && <p role="alert">{message}</p>}
    </div>
  );
}

type Pair = Record<Slot, Exposure>;
interface PreviewProps {
  mode: Mode;
  amount: number;
  choose: (mode: Mode) => void;
  adjust: (value: number) => void;
  pair: Pair;
  setPair: (p: Pair) => void;
  edit: (slot: Slot) => void;
  download: BlobDownload;
}

function Preview({ pair, setPair, edit, download, mode, amount, choose, adjust }: PreviewProps) {
  const { A, B } = pair;
  const canvas = useRef<HTMLCanvasElement>(null);

  const [message, setMessage] = useState('');
  const [saving, setSaving] = useState(false);
  useEffect(() => {
    if (!canvas.current) return;
    try {
      const ctx = surface(canvas.current, A.canvas.width, A.canvas.height);
      compare(ctx, A, B, mode, amount);
    } catch {
      setMessage('Unable to render these positions. Try another video.');
    }
  }, [A.canvas, B.canvas, mode, amount, A, B]);
  function drag(node: HTMLCanvasElement, x: number) {
    const box = node.getBoundingClientRect();
    if (box.height > 0 && box.width > 0) adjust(wipePosition(box, node.width, node.height, x));
  }
  async function exportLesson() {
    setSaving(true);
    setMessage('');
    try {
      const sheet = lesson(A, B, mode, amount);
      const blob = await new Promise<Blob | null>((resolve) => sheet.toBlob(resolve, 'image/png'));
      if (!blob) throw new Error('PNG encoding failed.');
      download(blob, 'swing-positions.png');
    } catch {
      setMessage('Cannot save the PNG. Check browser image and download support.');
    } finally {
      setSaving(false);
    }
  }
  return (
    <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_15rem]">
      <div className="min-w-0 space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-1">
          <span>
            B − A <strong className="tabular-nums">{delta(A.time, B.time)}</strong>
          </span>
          <span>{measure(mode, amount)}</span>
        </div>
        <canvas
          ref={canvas}
          aria-label="Composite of both positions"
          className={
            'w-full max-h-[43dvh] md:max-h-[58dvh] object-contain rounded-md bg-canvas ' +
            (mode === 'wipe' ? 'cursor-ew-resize touch-pan-y' : '')
          }
          onPointerDown={(e) => {
            if (mode !== 'wipe' || !e.isPrimary || e.button !== 0) return;
            e.currentTarget.setPointerCapture(e.pointerId);
            drag(e.currentTarget, e.clientX);
          }}
          onPointerMove={(e) => {
            if (mode === 'wipe' && e.currentTarget.hasPointerCapture(e.pointerId))
              drag(e.currentTarget, e.clientX);
          }}
        />
        <input
          aria-valuetext={measure(mode, amount)}
          type="range"
          value={amount}
          aria-label={mode === 'wipe' ? 'Wipe position' : 'B opacity'}
          min={0}
          max={100}
          className="w-full h-10"
          onChange={(e) => adjust(e.target.valueAsNumber)}
        />
        <div className="flex flex-wrap items-center gap-2">
          {(['wipe', 'blend'] as const).map((m) => (
            <Button
              size="sm"
              key={m}
              variant={mode === m ? 'primary' : 'secondary'}
              aria-pressed={mode === m}
              onClick={() => choose(m)}
            >
              {m === 'wipe' ? 'Wipe' : 'Blend'}
            </Button>
          ))}
          <Button size="sm" variant="secondary" onClick={() => setPair({ A: B, B: A })}>
            Swap A and B
          </Button>
        </div>
      </div>
      <div className="min-w-0 space-y-3">
        <p className="text-xs text-token-muted">
          {mode === 'wipe'
            ? 'Drag the divider across the image or use the slider.'
            : 'Move the slider to fade from A to B.'}
        </p>
        {(['A', 'B'] as const).map((k) => (
          <div key={k} className="space-y-1">
            <div className="flex flex-wrap justify-between items-center gap-1">
              <strong className="tabular-nums">
                {k} · {pair[k].time.toFixed(3)} s
              </strong>
              <Button size="sm" variant="secondary" onClick={() => edit(k)}>
                Change {k}
              </Button>
            </div>
            <input
              className="w-full rounded p-2 bg-canvas border border-token-border"
              maxLength={26}
              aria-label={k + ' label'}
              placeholder="Name this position"
              value={pair[k].label}
              onChange={(e) => setPair({ ...pair, [k]: { ...pair[k], label: e.target.value } })}
            />
          </div>
        ))}
        <Button
          className="w-full"
          onClick={exportLesson}
          disabled={saving}
          disabledReason="Preparing the image"
        >
          Save PNG
        </Button>
        {message && <p role="alert">{message}</p>}
      </div>
    </div>
  );
}

export function PositionStudio({ open, source, player, close, download = saveBlob }: Props) {
  const [mode, choose] = useState<Mode>('wipe');
  const [amount, adjust] = useState(50);
  const [pair, setPair] = useState<Partial<Pair>>({});
  const [slot, edit] = useState<Slot | null>('A');
  const { A, B } = pair;
  useEffect(() => {
    if (open) player.current?.pause();
  }, [open, player]);
  if (!open) return null;
  function pin(image: Exposure) {
    if (!slot) return;
    const other = slot === 'A' ? B : A;
    if (other) {
      if (image.time.toFixed(3) === other.time.toFixed(3))
        throw new Error('Choose a different player time.');
      if (image.canvas.width !== other.canvas.width || image.canvas.height !== other.canvas.height)
        throw new Error('Resolution changed. Clear the pair first.');
    }
    setPair({ ...pair, [slot]: { ...image, label: pair[slot]?.label ?? '' } });
    edit(other ? null : 'B');
  }
  return (
    <dialog
      ref={nativeDialogRef}
      onCancel={close}
      aria-label="Compare positions"
      className="m-auto max-h-[96dvh] w-[min(96vw,68rem)] overflow-y-auto rounded-xl border border-token-border bg-surface p-3 text-sm text-token-text backdrop:bg-black/80 sm:p-5"
    >
      <div className="flex items-center justify-between gap-2 mb-3">
        <h2 className="font-semibold text-lg">Compare positions</h2>
        <Button size="sm" variant="secondary" onClick={close}>
          Close
        </Button>
      </div>
      {slot ? (
        <Picker
          key={slot}
          slot={slot}
          source={source}
          player={player}
          start={pair[slot]?.time ?? A?.time}
          pin={pin}
          cancel={A && B ? () => edit(null) : undefined}
        />
      ) : (
        A &&
        B && (
          <Preview
            mode={mode}
            choose={choose}
            amount={amount}
            adjust={adjust}
            pair={{ A, B }}
            setPair={setPair}
            edit={edit}
            download={download}
          />
        )
      )}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-2 text-xs text-token-muted">
        <p>Use a fixed camera. Player times can show the same frame. Save before changing clips.</p>
        {(['A', 'B'] as const).map((key) => {
          const image = pair[key];
          return image && (
            <UsePosition
              key={key + image.time}
              player={player}
              source={source}
              label={'Use position ' + key}
              read={() => image.time}
              close={close}
            />
          );
        })}
        {A && (
          <Button
            size="sm"
            variant="ghost"
            onClick={() => {
              setPair({});
              choose('wipe');
              adjust(50);
              edit('A');
            }}
          >
            Clear pair
          </Button>
        )}
      </div>
    </dialog>
  );
}
