/**
 * Analysis Tools mount for the dynamic ISP ribbon (#16020).
 *
 * The ribbon, MacKenzie force arrows, and readout all come from
 * `IspDynamicScene`. This panel only accepts or refuses an `isp_scene.v1`
 * payload and chooses the frame those three views share.
 */
import { lazy, Suspense, useState } from 'react';
import {
  ispScenePayloadUsable,
  type IspDynamicSceneData,
} from '@/components/visualization/ispDynamicGeometry';

const IspDynamicScene = lazy(() =>
  import('@/components/visualization/IspDynamicScene').then((mod) => ({
    default: mod.IspDynamicScene,
  })),
);

const UNAVAILABLE =
  'ISP scene unavailable. Load an isp_scene.v1 payload (world Z-up, tension-positive, force in N, length in m, time in s) to draw the ribbon and MacKenzie force arrows.';

/**
 * Accept a payload the dynamic view can draw.
 *
 * Preconditions: `raw` is the parsed JSON value of a candidate scene.
 * Postcondition: the result is either null or a scene `ispScenePayloadUsable`
 * accepts with at least one frame. A refused payload draws nothing.
 */
function usableIspDynamicScene(raw: unknown): IspDynamicSceneData | null {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return null;
  const scene = raw as IspDynamicSceneData;
  if (!Array.isArray(scene.frames) || scene.frames.length === 0) return null;
  return ispScenePayloadUsable(scene) ? scene : null;
}

/** Ribbon, force arrows, and the frame readout on the Analysis Tools page. */
export function IspDynamicPanel() {
  const [scene, setScene] = useState<IspDynamicSceneData | null>(null);
  const [frameIndex, setFrameIndex] = useState(0);
  const [notice, setNotice] = useState(UNAVAILABLE);
  const [showRibbon, setShowRibbon] = useState(true);

  const onFile = async (file: File | undefined) => {
    if (!file) return;
    let raw: unknown;
    try {
      raw = JSON.parse(await file.text()) as unknown;
    } catch {
      setScene(null);
      setNotice('ISP scene unavailable: the file is not JSON.');
      return;
    }
    const next = usableIspDynamicScene(raw);
    if (!next) {
      setScene(null);
      setNotice(UNAVAILABLE);
      return;
    }
    setScene(next);
    setFrameIndex(0);
  };

  const index = scene ? Math.min(frameIndex, scene.frames.length - 1) : 0;

  return (
    <section
      data-testid="isp-dynamic-panel"
      className="bg-surface rounded-lg border border-token-border p-4"
    >
      <div className="flex items-center justify-between gap-3 mb-3">
        <h3 className="text-sm font-semibold text-token-text">Dynamic ISP Ribbon</h3>
        <label className="text-xs text-token-muted flex items-center gap-2">
          <input
            type="checkbox"
            data-testid="isp-ribbon-toggle"
            checked={showRibbon}
            onChange={(event) => setShowRibbon(event.target.checked)}
          />
          Show Ribbon and Force Arrows
        </label>
      </div>
      <label className="text-xs text-token-muted block mb-3">
        ISP scene
        <input
          type="file"
          accept="application/json,.json"
          data-testid="isp-scene-file"
          className="block mt-1 text-xs text-token-text"
          onChange={(event) => {
            void onFile(event.target.files?.[0]);
          }}
        />
      </label>
      {scene === null ? (
        <p data-testid="isp-scene-unavailable" className="text-xs text-token-muted italic">
          {notice}
        </p>
      ) : (
        <div className="space-y-3">
          <label className="text-xs text-token-muted block">
            Frame {index + 1} / {scene.frames.length}
            <input
              type="range"
              min={0}
              max={scene.frames.length - 1}
              value={index}
              data-testid="isp-frame-slider"
              className="block w-full mt-1"
              onChange={(event) => setFrameIndex(Number(event.target.value))}
            />
          </label>
          {showRibbon ? (
            <Suspense fallback={<p className="text-xs text-token-muted">Loading ISP scene.</p>}>
              <IspDynamicScene scene={scene} frameIndex={index} />
            </Suspense>
          ) : null}
        </div>
      )}
    </section>
  );
}
