/** Three.js objects for one segmented trace (#17960). */
import { clipSegment } from './traces.mjs';

/** One line per run of measured frames, all reading one position buffer; a lone sample is a point. */
export function createTraceView(THREE, track, color) {
  const object = new THREE.Group(), range = { start: 0, count: 0 };
  const position = new THREE.BufferAttribute(track.positions, 3);
  const line = new THREE.LineBasicMaterial({ color }), dot = new THREE.PointsMaterial({ color, size: 5, sizeAttenuation: false });
  for (const { start, end } of track.segments) {
    const geometry = new THREE.BufferGeometry().setAttribute('position', position);
    geometry.setDrawRange(start, end - start + 1);
    const child = start === end ? new THREE.Points(geometry, dot) : new THREE.Line(geometry, line);
    // The shared buffer holds unmeasured frames, so its bounding sphere means nothing.
    child.frustumCulled = false;
    object.add(child);
  }
  return {
    object, track,
    /** Draw only frames [from, to]. */
    show(from, to) {
      for (let i = 0; i < track.segments.length; i++) {
        const child = object.children[i];
        clipSegment(track.segments[i], from, to, range);
        child.visible = range.count > 0;
        child.geometry.setDrawRange(range.start, range.count);
      }
    },
    dispose() {
      for (const child of object.children) child.geometry.dispose();
      line.dispose(); dot.dispose();
    },
  };
}
