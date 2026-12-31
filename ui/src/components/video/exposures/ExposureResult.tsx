import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { saveBlob } from '@/utils/saveBlob';
import { compose, type Exposure, type Mode } from './exposure';

const modes = { blend: 'Weighted Blend', darken: 'Darker Detail', lighten: 'Lighter Detail' };

function Thumbnail({ image }: { image: HTMLCanvasElement }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const ratio = Math.min(184 / image.width, 184 / image.height, 1);
  const width = Math.max(1, Math.round(image.width * ratio));
  const height = Math.max(1, Math.round(image.height * ratio));
  useLayoutEffect(() => {
    ref.current?.getContext('2d')?.drawImage(image, 0, 0, width, height);
  }, [image, width, height]);
  return (
    <canvas
      aria-hidden="true"
      ref={ref}
      width={width}
      height={height}
      className="block max-h-[12dvh] max-w-full"
    />
  );
}

function sheet(picture: HTMLCanvasElement, rows: Exposure[], mode: Mode, history: number) {
  const page = document.createElement('canvas');
  const width = 1200;
  const ratio = Math.min((width - 64) / picture.width, 1200 / picture.height);
  const h = Math.round(picture.height * ratio);
  const w = Math.round(picture.width * ratio);
  const step = (width - 64) / rows.length;
  const thumb = Math.min((step - 10) / picture.width, 238 / picture.height);
  const th = thumb * picture.height;
  const tw = thumb * picture.width;
  page.width = width;
  page.height = Math.ceil(246 + h + th);
  const ctx = page.getContext('2d');
  if (!ctx) throw new Error('Cannot create the exposure sheet.');
  ctx.fillStyle = '#102637';
  ctx.fillRect(0, 0, width, page.height);
  ctx.fillStyle = '#ffffff';
  ctx.font = 'bold 32px system-ui';
  ctx.fillText('Swing Exposures', 32, 48);
  ctx.fillStyle = '#b4dfed';
  ctx.font = '22px system-ui';
  ctx.fillText(modes[mode] + ' · ' + history + '% history · requested seek times', 32, 86);
  ctx.drawImage(picture, (width - w) / 2, 112, w, h);
  ctx.textAlign = 'center';
  rows.forEach(({ image, ms }, i) => {
    const center = 32 + step * (i + 0.5);
    ctx.drawImage(image, center - tw / 2, 138 + h, tw, th);
    ctx.fillText(ms + ' ms', center, 173 + h + th, step - 4);
  });
  ctx.font = '19px system-ui';
  ctx.fillText(
    'Adjacent requests may show the same decoded frame. Camera motion also leaves a trace.',
    width / 2,
    page.height - 26,
  );
  return page;
}

type ResultProps = {
  rows: Exposure[];
  mode: Mode;
  setMode: (mode: Mode) => void;
  history: number;
  setHistory: (strength: number) => void;
};
export function ExposureResult({ rows, mode, setMode, history, setHistory }: ResultProps) {
  const [index, select] = useState(-1);
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);
  const visible = useRef<HTMLCanvasElement>(null);
  const lifetime = useRef(0);
  const { width, height } = rows[0].image;
  const active = rows[index];
  useEffect(
    () => () => {
      lifetime.current++;
    },
    [],
  );
  useLayoutEffect(() => {
    const context = visible.current?.getContext('2d');
    if (!context) return;
    if (active) context.drawImage(active.image, 0, 0);
    else compose(context, rows, mode, history);
  }, [rows, mode, history, active]);

  function save() {
    const run = lifetime.current;
    setError('');
    setSaving(true);
    try {
      sheet(visible.current!, rows, mode, history).toBlob((blob) => {
        if (run !== lifetime.current) return;
        setSaving(false);
        if (blob) saveBlob(blob, 'swing-exposures.png');
        else setError('Cannot encode the sheet.');
      }, 'image/png');
    } catch {
      setSaving(false);
      setError('Cannot create the sheet.');
    }
  }

  return (
    <div className="space-y-3">
      <canvas
        ref={visible}
        width={width}
        height={height}
        role="img"
        aria-label={active ? 'Requested still at ' + active.ms + ' ms' : 'Composite swing'}
        className="mx-auto block max-h-[48dvh] max-w-full rounded-lg"
      />
      <div className="grid gap-2 sm:grid-cols-2">
        <label className="flex min-w-0 flex-col gap-1">
          Blend Mode
          <Select
            disabled={saving}
            value={mode}
            onChange={(event) => {
              select(-1);
              setMode(event.target.value as Mode);
            }}
          >
            {Object.entries(modes).map(([key, label]) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </Select>
        </label>
        <label className="flex min-w-0 flex-col gap-1">
          History Strength · {history}%
          <input
            aria-label="History Strength"
            type="range"
            min="0"
            max="100"
            disabled={saving}
            value={history}
            onChange={(event) => {
              select(-1);
              setHistory(event.target.valueAsNumber);
            }}
          />
        </label>
      </div>
      <div className="grid grid-cols-3 gap-2 sm:flex">
        {rows.map(({ image, ms }, i) => (
          <Button
            key={ms}
            aria-label={'View ' + ms + ' ms'}
            aria-pressed={index === i}
            variant={index === i ? 'primary' : 'secondary'}
            size="sm"
            className="min-w-0 flex-1 flex-col gap-1"
            onClick={() => select(i)}
          >
            <Thumbnail image={image} />
            {ms} ms
          </Button>
        ))}
      </div>
      <p className="text-xs text-token-muted">
        Requested times may show the same decoded picture. Camera movement also leaves a trace. Keep
        exports private.
      </p>
      <div className="flex flex-wrap gap-2">
        <Button variant="secondary" aria-pressed={!active} onClick={() => select(-1)}>
          Composite
        </Button>
        <Button
          onClick={save}
          disabled={!!active || saving}
          disabledReason={active ? 'Select Composite before exporting.' : 'Preparing the sheet.'}
        >
          Save Sheet PNG
        </Button>
      </div>
      {error && <p role="alert">{error}</p>}
    </div>
  );
}
