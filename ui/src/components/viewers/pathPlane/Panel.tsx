import { useMemo, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { Select } from '@/components/ui/Select';
import { saveBlob } from '@/utils/saveBlob';
import type { KinematicsDocument, Point } from '../kinematicsDocument';
import { PlaneView, DistanceView } from './Charts';
import { fitPathPlane } from './fit';
import { measurementCsv, planeSeparation, type Measurement } from './geometry';

type Props = {
  data: KinematicsDocument;
  start: number;
  end: number;
  frame: number;
  seek: (frame: number) => void;
};
type Pin = { name: string; normal: Point };

function measure(
  data: KinematicsDocument,
  start: number,
  end: number,
  joint: number,
): Measurement | string {
  const { frame_rate_hz: rate, up_axis: up } = data;
  if (end - start + 1 > 16384) return 'Select a range of at most 16,384 frames.';
  if (!Number.isFinite(end / rate)) return 'Choose a clip with finite sample times.';
  const points = data.frames.slice(start, end + 1).map((row) => row[joint]);
  try {
    const fit = fitPathPlane(points, up);
    return { fit, start, rate, joint, up, points };
  } catch (error) {
    return error instanceof Error ? error.message : 'Could not fit the selected path.';
  }
}

function mm(metres: number, signed = false) {
  const value = Number((1000 * metres).toFixed(1));
  return (signed && value > 0 ? '+' : '') + value.toFixed(1).replace('-', '−') + ' mm';
}

function Readings({
  measurement,
  index,
  name,
  seek,
}: {
  measurement: Measurement;
  index: number;
  name: string;
  seek: Props['seek'];
}) {
  const [azimuth, rotate] = useState(0),
    [tilt, tiltTo] = useState(45);
  const [failed, setFailed] = useState(false);
  const { fit, start, joint, points } = measurement;
  const current = 'Frame ' + (start + index + 1) + ' · ' + mm(fit.distances[index], true);
  function download() {
    try {
      const file = new Blob([measurementCsv(measurement)], { type: 'text/csv;charset=utf-8' });
      saveBlob(file, `plane-point-${joint}-frames-${start + 1}-${start + points.length}.csv`);
      setFailed(false);
    } catch {
      setFailed(true);
    }
  }
  return (
    <div className="space-y-3 tabular-nums">
      <dl className="flex flex-wrap gap-x-8 gap-y-2 rounded-lg bg-canvas p-3 [&_dt]:text-xs [&_dt]:text-token-muted [&_dd]:font-semibold">
        <div>
          <dt>Inclination to ground</dt>
          <dd>{fit.inclination.toFixed(1)}°</dd>
        </div>
        <div>
          <dt>RMS distance</dt>
          <dd>{mm(fit.rms)}</dd>
        </div>
        <div>
          <dt>Largest distance</dt>
          <dd>{mm(Math.abs(fit.distances[fit.peak]))}</dd>
        </div>
        <div>
          <dt>Recorded samples</dt>
          <dd>{points.length}</dd>
        </div>
      </dl>
      <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,18rem),1fr))] gap-3">
        <section className="min-w-0 rounded-lg border border-token-border p-3">
          <h4 className="font-semibold">Measured path</h4>
          <PlaneView measurement={measurement} index={index} azimuth={azimuth} tilt={tilt} name={name} />
          <div className="flex flex-wrap items-center gap-2">
            <Button size="sm" variant="secondary" onClick={() => tiltTo(0)}>
              Face-on
            </Button>
            <Button size="sm" variant="secondary" onClick={() => tiltTo(90)}>
              Edge-on
            </Button>
            <Button
              size="sm"
              variant="secondary"
              onClick={() => {
                tiltTo(45);
                rotate(0);
              }}
            >
              Reset view
            </Button>
          </div>
          <label className="mt-2 flex items-center gap-2">
            Tilt
            <input
              className="min-h-8 min-w-0 flex-1"
              aria-label="Plane view tilt"
              type="range"
              min={0}
              max={90}
              value={tilt}
              onChange={(e) => tiltTo(Number(e.target.value))}
            />
            <span className="w-10 text-right">{tilt}°</span>
          </label>
          <label className="flex items-center gap-2">
            Rotate
            <input
              className="min-h-8 min-w-0 flex-1"
              aria-label="Plane view rotation"
              type="range"
              min={-180}
              max={180}
              value={azimuth}
              onChange={(e) => rotate(Number(e.target.value))}
            />
            <span className="w-10 text-right">{azimuth}°</span>
          </label>
        </section>
        <section className="min-w-0 rounded-lg border border-token-border p-3">
          <h4 className="font-semibold">Signed distance to plane</h4>
          <DistanceView measurement={measurement} index={index} />
          <p className="font-semibold">{current}</p>
          <input
            className="w-full min-h-10"
            aria-label="Distance plot frame"
            aria-valuetext={current}
            type="range"
            min={start + 1}
            max={start + points.length}
            value={start + index + 1}
            onChange={(e) => seek(Number(e.target.value) - 1)}
          />
          <div className="flex flex-wrap gap-2">
            <Button size="sm" variant="secondary" onClick={() => seek(start + fit.peak)}>
              Largest deviation
            </Button>
            <Button size="sm" variant="secondary" onClick={download}>
              Save plane CSV
            </Button>
          </div>
          {failed && <p role="alert">Check browser download settings.</p>}
        </section>
      </div>
      <p className="text-xs text-token-muted">
        The circle starts the path and the square ends it. The dashed line is its projection onto the
        fitted plane. Positive distance follows the normal (X, Y, Z) [
        {fit.normal.map((v) => Number(v.toFixed(3))).join(', ')}] · {measurement.up.toUpperCase()} up.
        The graph rescales for each fit.
      </p>
    </div>
  );
}

function Inspector({ data, start, end, frame, seek }: Props) {
  const [joint, select] = useState(0);
  const [pin, setPin] = useState<Pin | null>(null);
  const result = useMemo(() => measure(data, start, end, joint), [data, start, end, joint]);
  const name = data.joints[joint].name;
  const label = name + ' · Frames ' + (start + 1) + '–' + (end + 1);
  return (
    <div className="mt-3 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <label className="flex min-w-0 max-w-full flex-wrap items-center gap-2">
          Tracked point
          <Select
            aria-label="Tracked point"
            className="min-w-0 max-w-full"
            value={joint}
            onChange={(e) => select(Number(e.target.value))}
          >
            {data.joints.map((point, i) => (
              <option key={i} value={i}>
                {point.name}
              </option>
            ))}
          </Select>
        </label>
        <strong className="wrap-anywhere">{label}</strong>
        {typeof result !== 'string' && !pin && (
          <Button variant="secondary" onClick={() => setPin({ name: label, normal: result.fit.normal })}>
            Pin plane
          </Button>
        )}
      </div>
      {pin && (
        <div className="flex flex-wrap items-center gap-3 rounded-lg bg-canvas p-3">
          <span className="wrap-anywhere">Pinned · {pin.name}</span>
          {typeof result !== 'string' && (
            <strong>
              Plane separation · {planeSeparation(pin.normal, result.fit.normal).toFixed(1)}°
            </strong>
          )}
          <Button variant="secondary" size="sm" onClick={() => setPin(null)}>
            Clear pin
          </Button>
        </div>
      )}
      {typeof result === 'string' ? (
        <p role="status">{result}</p>
      ) : (
        <Readings measurement={result} index={frame - start} name={name} seek={seek} />
      )}
      <p className="text-xs text-token-muted">
        Set Start and Set End above to refit the selected point. Pin its plane to compare orientations
        across points or ranges. Separation is the smallest angle between planes. This describes the
        selected point only. Three noncollinear samples always fit exactly.
      </p>
    </div>
  );
}

/** Unmount the analysis when closed and discard any pin when a new clip arrives. */
export function PathPlane(props: Props) {
  const [open, toggle] = useState(false);
  const [source, replace] = useState({ clip: props.data, key: 0 });
  if (source.clip !== props.data) replace({ clip: props.data, key: source.key + 1 });
  return (
    <div className="mt-3 border-t border-token-border pt-3">
      <Button variant="secondary" aria-expanded={open} onClick={() => toggle(!open)}>
        {open ? 'Close path plane' : 'Inspect path plane'}
      </Button>
      {open && source.clip === props.data && <Inspector key={source.key} {...props} />}
    </div>
  );
}
