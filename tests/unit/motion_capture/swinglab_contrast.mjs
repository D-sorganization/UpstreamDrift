/** WCAG 2.1 contrast ratio for the SwingLab viewer tests (#17980). */

/** Precondition: `#rgb`, `#rrggbb`, `#rrggbbaa`, `rgb()` or `rgba()`. Returns [r, g, b, alpha]. */
function parseColor(text) {
  const hex = /^#([0-9a-f]{3}|[0-9a-f]{6}|[0-9a-f]{8})$/i.exec(text)?.[1];
  if (hex) {
    const full = hex.length === 3 ? [...hex].map((c) => c + c).join('') : hex;
    const [r, g, b, a = 255] = full.match(/../g).map((pair) => parseInt(pair, 16));
    return [r, g, b, a / 255];
  }
  const parts = /^rgba?\(([^)]+)\)$/.exec(text)?.[1].split(',').map(Number);
  if (!parts || parts.length < 3 || !parts.every(Number.isFinite)) throw new Error(`unsupported color: ${text}`);
  return [...parts.slice(0, 3), parts[3] ?? 1];
}

const over = ([r, g, b, a], under) => [r, g, b].map((c, i) => c * a + under[i] * (1 - a));

function luminance(rgb) {
  const [r, g, b] = rgb.map((c) => c / 255).map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** Contrast of `color` on `background`, both composited over the opaque `page` color. */
export function contrastRatio(color, background, page) {
  const surface = over(parseColor(background), parseColor(page));
  const [low, high] = [luminance(over(parseColor(color), surface)), luminance(surface)].sort((a, b) => a - b);
  return (high + 0.05) / (low + 0.05);
}
