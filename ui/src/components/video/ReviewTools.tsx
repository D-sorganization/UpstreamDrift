import { useEffect, useState, type RefObject } from 'react';
import { Button } from '@/components/ui/Button';
import { LessonControl } from './cues/LessonControl';
import type { useLesson } from './cues/useLesson';
import { VideoLens } from './lens/VideoLens';
import { returnToPlayer } from './playerTime';
import { TraceButton } from './tracing/VideoTrace';

export type Review = 'trace' | 'positions' | 'pair';
interface Props {
  source: string;
  player: RefObject<HTMLVideoElement | null>;
  file: File;
  notebook: ReturnType<typeof useLesson>;
  open: (tool: Review) => void;
}

function PlayerClock({ player, source }: Pick<Props, 'player' | 'source'>) {
  const [time, show] = useState<number | null>(null);
  useEffect(() => {
    const video = player.current;
    if (!video) return;
    const events = ['loadedmetadata', 'timeupdate', 'seeked', 'error', 'emptied'];
    function refresh() {
      show(
        video &&
          video.currentSrc === source &&
          video.readyState &&
          !video.error &&
          Number.isFinite(video.currentTime)
          ? video.currentTime
          : null,
      );
    }
    refresh();
    for (const event of events) video.addEventListener(event, refresh);
    return () => {
      for (const event of events) video.removeEventListener(event, refresh);
    };
  }, [source, player]);
  return (
    <span className="text-sm tabular-nums text-token-muted">
      {time === null ? '—' : time.toFixed(3) + ' s'}
    </span>
  );
}

/** Both responsive control panels use the same page-owned recording and notebook. */
export function ReviewTools({ source, player, file, notebook, open }: Props) {
  return (
    <section
      aria-label="Local review"
      className="space-y-2 rounded-lg border border-token-border p-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-semibold">Local review</h3>
        <PlayerClock key={source} player={player} source={source} />
      </div>
      <p className="text-xs text-token-muted">
        Review this clip without uploading. Use a position to move the player.
      </p>
      <VideoLens source={source} player={player} />
      <TraceButton open={() => open('trace')} />
      <Button
        className="w-full"
        size="sm"
        variant="secondary"
        aria-haspopup="dialog"
        onClick={() => open('positions')}
      >
        Compare positions
      </Button>
      <LessonControl
        key={source}
        notebook={notebook}
        source={source}
        file={file}
        player={player}
        onApply={(time) => returnToPlayer(player.current, source, time)}
      />
      <div className="border-t border-token-border pt-2">
        <Button
          size="sm"
          variant="secondary"
          className="w-full"
          aria-haspopup="dialog"
          onClick={() => {
            player.current?.pause();
            open('pair');
          }}
        >
          Compare Videos
        </Button>
        <p className="mt-1 text-xs text-token-muted">Two clips with independent clocks</p>
      </div>
    </section>
  );
}
