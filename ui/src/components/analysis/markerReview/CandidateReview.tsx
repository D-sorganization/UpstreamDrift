import { lazy, Suspense, useEffect, useState } from 'react';
import { fetchCandidatePreviewFrame, type CandidatePreviewFrame } from '@/api/matchedSwings';
import { Button } from '@/components/ui/Button';
import { ErrorBoundary } from '@/components/ui/ErrorBoundary';
import { validJoint } from './markerFit';
import { MarkerPlot } from './MarkerPlot';

const Skeleton = lazy(() => import('@/components/visualization/MocapSkeleton3D'));

function Frames({ runId }: { runId: string }) {
  const [requested, request] = useState(0);
  const [frame, setFrame] = useState<CandidatePreviewFrame | null>(null);
  const [failed, setFailed] = useState(false);
  const [revision, retry] = useState(0);

  useEffect(() => {
    let active = true;
    // Coalesce slider input before asking the backend to open the candidate.
    const handle = setTimeout(
      async () => {
        try {
          const data = await fetchCandidatePreviewFrame(runId, requested);
          if (!active) return;
          if (
            data.id !== runId ||
            data.frame_index !== requested ||
            !Number.isSafeInteger(data.frame_count) ||
            data.frame_count <= requested ||
            !Array.isArray(data.joints) ||
            !data.joints.every(validJoint) ||
            (data.target_markers != null && !Array.isArray(data.target_markers))
          ) {
            throw new Error('Candidate frame mismatch');
          }
          setFrame(data);
        } catch {
          if (active) setFailed(true);
        }
      },
      requested === 0 ? 0 : 70,
    );
    return () => {
      active = false;
      clearTimeout(handle);
    };
  }, [runId, requested, revision]);

  const pending = frame?.frame_index !== requested;
  return (
    <>
      {frame && (
        <div className="mb-2 flex flex-wrap items-center gap-3 text-sm text-token-muted">
          <span>
            Frame {frame.frame_index + 1} / {frame.frame_count}
          </span>
          {frame.frame_count > 1 && (
            <input
              type="range"
              className="min-h-9 min-w-0 flex-1"
              min={0}
              max={frame.frame_count - 1}
              value={requested}
              aria-label="Preview frame"
              aria-valuetext={`Frame ${requested + 1}`}
              onChange={(e) => {
                setFailed(false);
                request(Number(e.target.value));
              }}
            />
          )}
        </div>
      )}
      {failed ? (
        <p role="alert" className="flex flex-wrap items-center gap-2 text-sm">
          Frame unavailable ({requested + 1}).{' '}
          <Button
            variant="secondary"
            onClick={() => {
              setFailed(false);
              retry((n) => n + 1);
            }}
          >
            Retry
          </Button>
        </p>
      ) : (
        pending && (
          <p role="status" className="text-xs">
            Loading frame {requested + 1}…
          </p>
        )
      )}
      {frame &&
        (frame.joints.length ? (
          <>
            <div className="h-64 overflow-hidden rounded border border-token-border">
              <ErrorBoundary fallback="3D View Unavailable">
                <Suspense fallback="Loading 3D preview…">
                  <Skeleton joints={frame.joints} />
                </Suspense>
              </ErrorBoundary>
            </div>
            <MarkerPlot frame={frame} />
          </>
        ) : (
          <p>No candidate marker preview available.</p>
        ))}
    </>
  );
}

export function CandidateReview({ runId }: { runId: string | null }) {
  return (
    <section className="min-h-[18rem] min-w-0 rounded border border-token-border bg-surface p-3">
      <h3 className="mb-2 text-sm font-medium text-token-text">3D Marker Preview</h3>
      {runId ? (
        <Frames key={runId} runId={runId} />
      ) : (
        <p className="text-xs text-token-muted">No candidate marker preview available.</p>
      )}
    </section>
  );
}
