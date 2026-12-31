/** A time scale on an inclusive range, with zero at a recorded sample. */
export function clock(start: number, end: number, zero: number, rate: number) {
  if (![start, end, zero].every(Number.isSafeInteger) || start < 0 || end <= start || zero < 0 ||
      !Number.isFinite(rate) || rate <= 0 || !Number.isFinite(Math.max(end, zero) * 1000 / rate))
    throw new RangeError("Expected a finite clock and a range of recorded frames");

  const ms = (index: number) => (index - zero) * 1000 / rate;
  function frameAt(offset: number) {
    if (!Number.isFinite(offset) || offset < ms(start) || offset > ms(end)) return null;
    const frames = offset * (rate / 1000);
    // Compute the tie on a relative clock before adding the absolute sample index.
    const tolerance = 8 * Number.EPSILON * Math.max(1, Math.abs(frames));
    return zero + Math.ceil(frames - 0.5 - tolerance);
  }

  const span = end - start;
  const step = Math.ceil(span / 20);
  const first = zero + Math.ceil((start - zero) / step) * step;
  const ticks: number[] = [];
  for (let index = first; index <= end; index += step) ticks.push(index);
  return { ms, frameAt, ticks, percent: (index: number) => (index - start) / span * 100 };
}

export function offsetText(ms: number) {
  if (!Number.isFinite(ms))
    throw new RangeError("Expected a finite millisecond offset");
  const value = Number(Math.abs(ms).toFixed(2));
  if (!value) return "0 ms";
  return (ms < 0 ? "−" : "+") + value + " ms";
}
