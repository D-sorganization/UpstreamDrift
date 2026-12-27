import { useEffect, useMemo, useRef, useState, type RefObject } from 'react';
import { createPortal } from 'react-dom';
import { nativeDialogRef } from '@/utils/nativeDialogRef';
import { Button } from '@/components/ui/Button';
import { Input } from '@/components/ui/Input';
import { Select } from '@/components/ui/Select';
import { saveBlob, type BlobDownload } from '@/utils/saveBlob';
import { AnglePlot } from './AnglePlot';
import { colors } from './palette';
import {
  angleAt,
  atTime,
  validScore,
  angleCsv,
  angleName,
  channels,
  difference,
  formatAngle,
  guideBand,
  type Reading,
  type Unit,
} from './series';

interface InspectorProps {
  poses: Reading[];
  source: string;
  videoRef: RefObject<HTMLVideoElement | null>;
  download?: BlobDownload;
}

function ReadingTable({
  poses,
  selected,
  current,
  pin,
  unit,
}: {
  poses: Reading[];
  selected: string[];
  current: number;
  pin: number;
  unit: Unit;
}) {
  return (
    <table className="w-full table-fixed text-right text-xs tabular-nums">
      <thead className="text-token-muted">
        <tr>
          <th className="w-[34%] text-left">Angle</th>
          <th>Pin</th>
          <th>Now</th>
          <th>Change</th>
        </tr>
      </thead>
      <tbody>
        {selected.map((key, i) => {
          const change = difference(poses, key, current, pin);
          const reading = (idx: number) => formatAngle(angleAt(poses, key, idx), unit);
          return (
            <tr key={key} className="border-t border-token-border">
              <th scope="row" className="py-2 text-left font-medium wrap-anywhere">
                <span style={{ color: colors[i] }}>
                  {i === 0 ? '━ ' : '┄ '}
                  {angleName(key)}
                </span>
              </th>
              <td>{reading(pin)}</td>
              <td>{reading(current)}</td>
              <td>
                {change !== null && change > 0 ? '+' : ''}
                {formatAngle(change, unit)}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

function FramePreview({ source, time }: { source: string; time: number }) {
  const ref = useRef<HTMLVideoElement>(null);
  const [failed, fail] = useState(false);
  useEffect(() => {
    const video = ref.current;
    if (!video) return;
    const move = () => {
      video.currentTime = time;
    };
    if (video.readyState >= 1) move();
    else video.addEventListener('loadedmetadata', move);
    return () => video.removeEventListener('loadedmetadata', move);
  }, [time]);
  return failed ? (
    <p>Frame preview unavailable</p>
  ) : (
    <video
      aria-label="Selected video pose"
      ref={ref}
      src={source}
      muted
      playsInline
      preload="auto"
      onError={() => fail(true)}
      className="h-44 w-full rounded-lg bg-canvas object-contain sm:h-64 lg:h-[min(48vh,26rem)]"
    />
  );
}

interface PanelProps {
  poses: Reading[];
  keys: string[];
  current: number;
  select: (index: number) => void;
  unit: Unit;
  pin: number;
}

function PosePanel({
  source,
  poses,
  keys,
  current,
  select,
  unit,
  pin,
  setPin,
}: PanelProps & {
  source: string;
  setPin: (index: number) => void;
}) {
  const { timestamp: time, confidence } = poses[current];
  return (
    <>
      {' '}
      <FramePreview source={source} time={time} />
      <p className="flex flex-wrap justify-between gap-1 text-xs tabular-nums">
        <strong>
          Pose {current + 1} of {poses.length} · {time.toFixed(3)} s
        </strong>
        <span>Confidence {validScore(confidence) ? (100 * confidence).toFixed(0) + '%' : '—'}</span>
      </p>
      <div className="flex flex-wrap gap-1">
        <Button
          size="sm"
          variant="secondary"
          onClick={() => select(current - 1)}
          disabled={current === 0}
          disabledReason="First available pose"
        >
          Previous pose
        </Button>
        <Button
          size="sm"
          variant="secondary"
          onClick={() => select(current + 1)}
          disabled={current === poses.length - 1}
          disabledReason="Last available pose"
        >
          Next pose
        </Button>
        <Button size="sm" onClick={() => setPin(current)}>
          Pin pose
        </Button>
      </div>
      <p className="text-xs text-token-muted">
        Pinned at {poses[pin].timestamp.toFixed(3)} s · Change is current minus pinned.
      </p>
      <ReadingTable poses={poses} selected={keys} current={current} pin={pin} unit={unit} />
    </>
  );
}

function ChannelControls({
  names,
  a,
  b,
  setA,
  setB,
  unit,
  setUnit,
}: {
  names: string[];
  a: string;
  b: string;
  setA: (key: string) => void;
  setB: (key: string) => void;
  unit: Unit;
  setUnit: (unit: Unit) => void;
}) {
  const options = (list: string[]) =>
    list.map((k) => (
      <option value={k} key={k}>
        {angleName(k)}
      </option>
    ));
  return (
    <div className="flex flex-wrap items-center gap-2">
      <Select
        className="min-w-0 max-w-full flex-1 basis-36"
        inputSize="sm"
        aria-label="Primary angle"
        value={a}
        onChange={(e) => {
          if (e.target.value === b) setB(a);
          setA(e.target.value);
        }}
      >
        {options(names)}
      </Select>
      <Select
        className="min-w-0 max-w-full flex-1 basis-36"
        inputSize="sm"
        aria-label="Comparison angle"
        value={b}
        onChange={(e) => setB(e.target.value)}
      >
        <option value="">Single curve</option>
        {options(names.filter((k) => k !== a))}
      </Select>
      <Select
        inputSize="sm"
        aria-label="Angle units"
        value={unit}
        onChange={(e) => setUnit(e.target.value === 'rad' ? 'rad' : 'deg')}
      >
        <option value="deg">Degrees</option>
        <option value="rad">Radians</option>
      </Select>
    </div>
  );
}

function ChartPanel({ poses, keys, current, select, unit, pin }: PanelProps) {
  const [guide, setGuide] = useState(false);
  const [low, setLow] = useState('60');
  const [high, setHigh] = useState('120');
  const band = guide ? guideBand(low, high) : null;
  return (
    <>
      {' '}
      <AnglePlot
        poses={poses}
        current={current}
        pin={pin}
        band={band}
        select={select}
        keys={keys}
        unit={unit}
      />
      <p className="text-xs text-token-muted">
        Scrub the plot or use arrow keys. Dots are estimates. Lines stop at missing angles and gaps
        over 100 ms.
      </p>
      <div className="flex flex-wrap items-center gap-2">
        <label className="flex min-h-11 items-center gap-2">
          <input type="checkbox" checked={guide} onChange={(e) => setGuide(e.target.checked)} />
          Coach range
        </label>
        {guide && (
          <>
            <Input
              inputSize="sm"
              className="w-20"
              type="number"
              min={0}
              max={180}
              aria-label="Lower bound in degrees"
              value={low}
              onChange={(e) => setLow(e.target.value)}
            />{' '}
            to
            <Input
              inputSize="sm"
              className="w-20"
              type="number"
              min={0}
              max={180}
              aria-label="Upper bound in degrees"
              value={high}
              onChange={(e) => setHigh(e.target.value)}
            />
            °
          </>
        )}
      </div>
      {guide && !band && <p role="alert">Use 0–180°, with the lower value first.</p>}
      <p className="text-xs text-token-muted">
        A straight limb approaches 180°. The shoulder–hip line angle uses image coordinates. Camera
        placement affects both. Changes use unrounded values. The shaded range is a visual guide
        only.
      </p>
    </>
  );
}

function Detail({
  poses,
  index,
  source,
  videoRef,
  download = saveBlob,
  names,
  stale,
  close,
}: InspectorProps & { index: number; names: string[]; stale: boolean; close: () => void }) {
  const [current, select] = useState(index);
  const [pin, setPin] = useState(index);
  const [a, setA] = useState(names[0]);
  const [b, setB] = useState(names[1] ?? '');
  const [unit, setUnit] = useState<Unit>('deg');
  const keys = b ? [a, b] : [a];
  const time = poses[current].timestamp;
  // The page hides whichever controls panel is not in use at this width. Keep the dialog outside.
  return createPortal(
    <dialog
      ref={nativeDialogRef}
      aria-label="Angle inspector"
      onCancel={close}
      className="m-auto max-h-[95dvh] w-[min(96vw,72rem)] overflow-y-auto rounded-xl border border-token-border bg-surface p-3 text-sm text-token-text backdrop:bg-black/80 sm:p-5"
    >
      <header className="mb-3 flex flex-wrap items-center justify-between gap-1">
        <h2 className="text-lg font-semibold">Angle inspector</h2>
        <Button size="sm" variant="secondary" onClick={close}>
          Close inspector
        </Button>
      </header>
      {stale && (
        <p role="status" className="mb-3">
          A newer analysis is ready. Close and reopen the inspector to use it.
        </p>
      )}
      <div className="grid gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
        <div className="min-w-0 space-y-2">
          <PosePanel
            source={source}
            poses={poses}
            keys={keys}
            current={current}
            select={select}
            unit={unit}
            pin={pin}
            setPin={setPin}
          />
        </div>
        <div className="min-w-0 space-y-3">
          <ChannelControls
            names={names}
            a={a}
            b={b}
            setA={setA}
            setB={setB}
            unit={unit}
            setUnit={setUnit}
          />
          <ChartPanel
            poses={poses}
            keys={keys}
            current={current}
            select={select}
            unit={unit}
            pin={pin}
          />
        </div>
      </div>
      <footer className="mt-4 flex flex-wrap justify-end gap-2">
        <Button
          variant="secondary"
          onClick={() =>
            download(
              new Blob([angleCsv(poses, keys, unit, pin)], { type: 'text/csv;charset=utf-8' }),
              'swing-angles.csv',
            )
          }
        >
          Export CSV
        </Button>
        <Button
          onClick={() => {
            if (videoRef.current) videoRef.current.currentTime = time;
            close();
          }}
        >
          Use this pose
        </Button>
      </footer>
    </dialog>,
    document.body,
  );
}

interface Session {
  poses: Reading[];
  names: string[];
  index: number;
}

/** Inspect the analysis that was current on opening. A later result must not move the pin. */
export function AngleInspector(props: InspectorProps) {
  const { poses, videoRef } = props;
  const [session, setSession] = useState<Session | null>(null);
  const names = useMemo(() => channels(poses), [poses]);
  function open() {
    const video = videoRef.current;
    video?.pause();
    setSession({ poses, names, index: atTime(poses, video?.currentTime ?? 0) });
  }
  return (
    <>
      {names.length > 0 && (
        <Button
          className="w-full"
          size="sm"
          variant="secondary"
          aria-haspopup="dialog"
          onClick={open}
        >
          Inspect angles
        </Button>
      )}
      {session && (
        <Detail
          {...props}
          {...session}
          stale={poses !== session.poses}
          close={() => setSession(null)}
        />
      )}
    </>
  );
}
