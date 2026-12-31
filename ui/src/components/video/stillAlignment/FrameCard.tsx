import { useEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui/Button';
import { snapshotSize } from './alignment';
import { LandmarkPicker, type Still } from './LandmarkPicker';

export function FrameCard({
  side,
  still,
  onUpdate,
}: {
  side: string;
  still: Still | null;
  onUpdate: (next: Still | null) => void;
}) {
  const player = useRef<HTMLVideoElement>(null);
  const [source, setSource] = useState('');
  const [ready, setReady] = useState(false);
  const [error, setError] = useState('');
  useEffect(
    () => () => {
      if (source) URL.revokeObjectURL(source);
    },
    [source],
  );

  function pin() {
    const video = player.current;
    if (!video) return;
    video.pause();
    const size = snapshotSize(video.videoWidth, video.videoHeight);
    if (!size || video.seeking || video.readyState < 2) {
      setError('Wait for the frame to load and pin again.');
      return;
    }
    try {
      const canvas = document.createElement('canvas');
      Object.assign(canvas, size);
      const context = canvas.getContext('2d');
      if (!context) throw new Error('Canvas unavailable');
      context.drawImage(video, 0, 0, size.width, size.height);
      onUpdate({ ...size, url: canvas.toDataURL(), time: video.currentTime, marks: [] });
      setError('');
    } catch {
      setError('Cannot copy this frame. Try a different clip.');
    }
  }

  return (
    <section className="min-w-0 space-y-3 rounded-lg border border-token-border bg-surface p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-semibold">{side === 'A' ? 'A · Reference' : 'B · Player'}</h3>
        {still && (
          <span className="text-xs tabular-nums text-token-muted">
            {still.time.toFixed(3)} s · {still.width} × {still.height}
          </span>
        )}
      </div>
      <input
        type="file"
        aria-label={'Video ' + side}
        accept="video/*"
        className="w-full text-sm"
        onChange={(event) => {
          const file = event.target.files?.[0];
          if (!file) return;
          setSource(URL.createObjectURL(file));
          setReady(false);
          setError('');
          onUpdate(null);
        }}
      />
      {source && (
        <video
          ref={player}
          key={source}
          aria-label={'Playback ' + side}
          src={source}
          className="max-h-[50dvh] w-full rounded"
          controls
          playsInline
          muted
          hidden={!!still}
          onLoadedData={() => setReady(true)}
          onError={() => {
            setReady(false);
            setError('Cannot decode this video. Choose another file.');
          }}
        />
      )}
      {error && <p role="alert">{error}</p>}
      {still ? (
        <>
          <LandmarkPicker side={side} still={still} onUpdate={onUpdate} />
          <Button variant="secondary" onClick={() => onUpdate(null)}>
            Change {side}
          </Button>
        </>
      ) : (
        <Button disabled={!ready} disabledReason="Load a video to select a still." onClick={pin}>
          Pin {side}
        </Button>
      )}
    </section>
  );
}
