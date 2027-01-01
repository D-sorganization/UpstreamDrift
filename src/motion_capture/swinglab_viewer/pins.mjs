/** Zero-based P1–P10. Guides divide the space between manual edits, never measured events. */
const FINISH_PIN = 9;

export function eventPins(count) {
  if (!Number.isSafeInteger(count) || count <= FINISH_PIN) throw new RangeError('Ten events need at least ten frames.');
  const anchors = new Map(), frames = Array(FINISH_PIN + 1).fill(0);
  function refresh() {
    frames[0] = anchors.get(0) ?? 0;
    let left = 0;
    for (let right = 1; right <= FINISH_PIN; right++) {
      if (!anchors.has(right) && right !== FINISH_PIN) continue;
      const end = anchors.get(right) ?? count - 1;
      for (let i = left + 1; i <= right; i++) {
        frames[i] = frames[left] + Math.round((end - frames[left]) * (i - left) / (right - left));
      }
      left = right;
    }
  }

  /** Reserve at least one frame per intervening guide on both sides. */
  function bounds(index) {
    if (!Number.isInteger(index) || index < 0 || index > FINISH_PIN) throw new RangeError('Unknown event.');
    let min = index, max = count - 1 - (FINISH_PIN - index);
    for (const [i, f] of anchors) {
      if (i < index) min = Math.max(min, f + index - i);
      if (i > index) max = Math.min(max, f + index - i);
    }
    return [min, max];
  }

  refresh();
  return {
    frames, bounds, edited: (i) => anchors.has(i),
    reset() { anchors.clear(); refresh(); },
    set(index, frame) {
      const [min, max] = bounds(index);
      if (!Number.isInteger(frame) || frame < min || frame > max) throw new RangeError('Pins must stay in order.');
      anchors.set(index, frame);
      refresh();
    },
  };
}

/** Map only the displayed sample. Keep native clocks and measured tracks untouched. */
export function ghostFrame(primary, ghost, frame) {
  const a = primary.frames, b = ghost.frames;
  if (frame < a[0] || frame > a[FINISH_PIN]) return null;
  let i = 0;
  while (frame > a[i + 1]) i++;
  const phase = (frame - a[i]) / (a[i + 1] - a[i]);
  return Math.round(b[i] + phase * (b[i + 1] - b[i]));
}
