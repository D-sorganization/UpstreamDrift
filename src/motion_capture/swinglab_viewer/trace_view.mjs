/** Three.js objects for one segmented trace (#17960) and its interpolated bridges (#17962). */
import { clipSegment } from './traces.mjs';

const BRIDGE_COLOR = 0xffb020;

/** One line per run of measured frames, all reading one position buffer; a lone sample is a point.
 * Interpolated bridges are separate lines in their own color. */
export function createTraceView(THREE, track, color = 0xffffff) {
  const object = new THREE.Group(), range = { start: 0, count: 0 };
  const position = new THREE.BufferAttribute(track.positions, 3);
  const spans = [...track.segments, ...(track.bridges ?? [])];
  const line = new THREE.LineBasicMaterial({ color }), bridge = new THREE.LineBasicMaterial({ color: BRIDGE_COLOR, transparent: true, opacity: 0.6 });
  const dot = new THREE.PointsMaterial({ color, size: 5, sizeAttenuation: false });
  for (const [i, { start, end }] of spans.entries()) {
    const geometry = new THREE.BufferGeometry().setAttribute('position', position);
    geometry.setDrawRange(start, end - start + 1);
    const child = start === end ? new THREE.Points(geometry, dot) : new THREE.Line(geometry, i < track.segments.length ? line : bridge);
    // The shared buffer holds unmeasured frames, so its bounding sphere means nothing.
    child.frustumCulled = false;
    object.add(child);
  }
  return {
    object, track,
    setColor(hex) { line.color.setHex(hex); dot.color.setHex(hex); },
    /** Draw only frames [from, to]. */
    show(from, to) {
      for (let i = 0; i < spans.length; i++) {
        const child = object.children[i];
        clipSegment(spans[i], from, to, range);
        child.visible = range.count > 0;
        child.geometry.setDrawRange(range.start, range.count);
      }
    },
    dispose() {
      for (const child of object.children) child.geometry.dispose();
      line.dispose(); bridge.dispose(); dot.dispose();
    },
  };
}
