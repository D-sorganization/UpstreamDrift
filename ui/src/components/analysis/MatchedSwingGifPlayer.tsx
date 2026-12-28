/** Frame-exact matched swing playback (#11987, #17590). */
import { useEffect, useId, useState } from 'react';
import { fetchMatchedSwingAnimationInfo } from '@/api/matchedSwings';
import { Button } from '@/components/ui/Button';
import { buildGifClock, type GifClock } from './matchedReplay/gifClock';
import { GifReview } from './matchedReplay/GifReview';

function InactivePlayer({ message }: { message: string }) {
  const description = useId();
  return (
    <div className="flex flex-col items-center gap-2">
      <p id={description} className="text-xs text-token-muted">
        {message}
      </p>
      <div className="flex flex-wrap gap-2">
        {['Play', 'Pause', 'Restart'].map((label) => (
          <Button key={label} size="sm" disabled aria-describedby={description} title={message}>
            {label}
          </Button>
        ))}
      </div>
    </div>
  );
}

function RunPlayer({ runId }: { runId: string }) {
  const [clock, setClock] = useState<GifClock | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetchMatchedSwingAnimationInfo(runId)
      .then((info) => {
        if (!cancelled) setClock(buildGifClock(info));
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      cancelled = true;
    };
  }, [runId]);

  if (!clock)
    return (
      <InactivePlayer
        message={error === null ? 'Loading animation…' : `Animation unavailable: ${error}`}
      />
    );
  return <GifReview clock={clock} runId={runId} />;
}

export function MatchedSwingGifPlayer({
  runId,
  hasAnimation,
}: {
  runId: string;
  hasAnimation: boolean;
}) {
  return hasAnimation ? (
    <RunPlayer key={runId} runId={runId} />
  ) : (
    <InactivePlayer message="No animation artefact for this run." />
  );
}

export default MatchedSwingGifPlayer;
