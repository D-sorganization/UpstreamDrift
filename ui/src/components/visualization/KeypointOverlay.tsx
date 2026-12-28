export interface ImageLandmark {
  x: number;
  y: number;
  visibility: number | null;
}

/** Shared image-space overlay. A missing detector visibility stays unknown. */
export function KeypointOverlay({
  points,
  coordinates,
  width,
  height,
  showVisibility = false,
  scoreStyle = false,
  purpose = 'observations',
}: {
  points: Record<string, ImageLandmark>;
  coordinates: 'normalized_image_xy' | 'image_pixels';
  width: number;
  height: number;
  showVisibility?: boolean;
  scoreStyle?: boolean;
  purpose?: 'observations' | 'native_model';
}) {
  if (Object.keys(points).length === 0) return null;
  const radius = scoreStyle ? Math.max(4, Math.min(width, height) / 120) : 4;
  const normalized = coordinates === 'normalized_image_xy';
  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="absolute inset-0 w-full h-full pointer-events-none"
      data-testid="pose-overlay"
      aria-label={
        purpose === 'native_model' ? 'Native Model Projection' : 'Image Landmark Observations'
      }
    >
      {Object.entries(points).map(([name, point]) => (
        <circle
          key={name}
          cx={point.x * (normalized ? width : 1)}
          cy={point.y * (normalized ? height : 1)}
          r={radius}
          fillOpacity={
            scoreStyle ? (point.visibility === null ? 0 : 0.3 + 0.7 * point.visibility) : undefined
          }
          strokeWidth={scoreStyle ? radius / 3 : undefined}
          style={
            scoreStyle && point.visibility === null
              ? { stroke: 'var(--sidekick-color-warning)' }
              : undefined
          }
          className={
            purpose === 'native_model'
              ? 'fill-orange-400 stroke-white'
              : showVisibility && point.visibility === null
                ? 'fill-amber-300 stroke-white'
                : 'fill-emerald-400 stroke-white'
          }
        >
          <title>
            {name}:{' '}
            {point.visibility === null
              ? 'Visibility Unknown'
              : `Visibility ${point.visibility.toFixed(2)}`}
          </title>
        </circle>
      ))}
    </svg>
  );
}
