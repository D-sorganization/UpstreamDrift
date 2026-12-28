import { createContext, useContext } from 'react';
import type { ImageLandmark } from '@/components/visualization/KeypointOverlay';

export interface ImageDetections {
  coordinate_system?: 'normalized_image_xy' | 'image_pixels' | null;
  keypoints: Record<string, number[]>;
  keypoint_confidence?: Record<string, number>;
}

/** Only legacy payloads omit the coordinate convention. Null is explicitly unknown. */
export function observations(frame: ImageDetections, floor: number) {
  const space = frame.coordinate_system;
  const coordinates = space === undefined ? 'image_pixels' : space;
  if (coordinates !== 'normalized_image_xy' && coordinates !== 'image_pixels') return null;
  const shown: [string, ImageLandmark][] = [];
  let unknown = 0;
  let total = 0;
  for (const [name, xy] of Object.entries(frame.keypoints ?? {})) {
    if (!Array.isArray(xy) || !Number.isFinite(xy[0]) || !Number.isFinite(xy[1])) continue;
    total++;
    const score = frame.keypoint_confidence?.[name];
    const visibility = typeof score === 'number' && score >= 0 && score <= 1 ? score : null;
    if (visibility === null) unknown++;
    if (floor > 0 && (visibility === null || visibility < floor)) continue;
    shown.push([name, { x: xy[0], y: xy[1], visibility }]);
  }
  return { points: Object.fromEntries(shown), total, unknown, visible: shown.length, coordinates };
}

export const LandmarkFilter = createContext<{
  floor: number;
  setFloor: (value: number) => void;
} | null>(null);

export function useLandmarks(frame: ImageDetections) {
  return observations(frame, useContext(LandmarkFilter)?.floor ?? 0);
}
