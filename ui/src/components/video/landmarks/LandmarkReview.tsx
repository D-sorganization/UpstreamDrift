import { useContext, useMemo, useState, type ReactNode } from 'react';
import { LandmarkFilter, observations, type ImageDetections } from './observations';

/** Scope the display choice to one player, shared by its controls and overlay. */
export function LandmarkReview({ children }: { children: ReactNode }) {
  const [floor, setFloor] = useState(0);
  const filter = useMemo(() => ({ floor, setFloor }), [floor]);
  return <LandmarkFilter.Provider value={filter}>{children}</LandmarkFilter.Provider>;
}

export function LandmarkControl({ frame }: { frame: ImageDetections }) {
  const filter = useContext(LandmarkFilter);
  if (!filter) return null;
  const data = observations(frame, filter.floor);
  if (!data) return <p className="text-xs text-token-muted">Unsupported image coordinates</p>;
  if (!data.total) return <p className="text-xs text-token-muted">No usable image landmarks</p>;
  return (
    <div className="space-y-1 text-xs text-token-text">
      <label className="flex flex-wrap items-center justify-between gap-1">
        Landmark score floor
        <span className="tabular-nums">{filter.floor > 0 ? filter.floor.toFixed(2) : 'All'}</span>
        <input
          type="range"
          className="w-full touch-target"
          min={0}
          max={1}
          step={0.05}
          aria-label="Landmark score floor"
          value={filter.floor}
          onChange={(event) => filter.setFloor(event.target.valueAsNumber)}
        />
      </label>
      <p>
        {data.visible} of {data.total} shown · {data.unknown} unscored
      </p>
      <p className="text-token-muted">
        {filter.floor > 0 ? 'Unscored points hidden.' : 'Amber rings mark unscored points.'} Angles
        use the original detection.
      </p>
    </div>
  );
}
