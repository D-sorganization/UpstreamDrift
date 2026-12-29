/** Fixed-camera comparison of two paused images. Times are player seconds. */
export interface Exposure {
  readonly canvas: HTMLCanvasElement;
  readonly label: string;
  readonly time: number;
}
export type Mode = 'wipe' | 'blend';

export function dimensions(w: number, h: number): [number, number] {
  if (![w, h].every((n) => Number.isSafeInteger(n) && n > 0)) {
    throw new Error('Wait for a video frame.');
  }
  const scale = Math.min(1, 1440 / Math.max(w, h));
  return [Math.max(1, Math.round(w * scale)), Math.max(1, Math.round(h * scale))];
}

export function delta(a: number, b: number) {
  const ms = Math.round(Math.abs(b - a) * 1000);
  return (ms === 0 ? '' : b > a ? '+' : '−') + ms + ' ms';
}

export function surface(canvas: HTMLCanvasElement, w: number, h: number) {
  canvas.width = w;
  canvas.height = h;
  const context = canvas.getContext('2d');
  if (!context) throw new Error('Unable to draw this comparison on this device.');
  return context;
}

export function capture(video: HTMLVideoElement): Exposure {
  if (!video.paused || video.seeking || video.error || video.readyState < 2) {
    throw new Error('Pause and wait for a decoded frame.');
  }
  const time = video.currentTime;
  if (!Number.isFinite(time) || time < 0) throw new Error('Wait for a valid player time.');
  const [w, h] = dimensions(video.videoWidth, video.videoHeight);
  const canvas = document.createElement('canvas');
  surface(canvas, w, h).drawImage(video, 0, 0, w, h);
  return { canvas, time, label: '' };
}

/** Mask the left part of B without stretching or translating either image. */
export function compare(
  ctx: CanvasRenderingContext2D,
  a: Exposure,
  b: Exposure,
  mode: Mode,
  percent: number,
) {
  const { width: w, height: h } = a.canvas;
  if (w !== b.canvas.width || h !== b.canvas.height)
    throw new Error('The resolution changed. Clear the pair and try again.');
  if (!(percent >= 0 && percent <= 100)) throw new Error('Use a percentage between 0 and 100.');
  ctx.save();
  try {
    ctx.drawImage(a.canvas, 0, 0);
    if (mode === 'blend') {
      ctx.globalAlpha = percent / 100;
      ctx.drawImage(b.canvas, 0, 0);
    } else {
      const cut = Math.round((w * percent) / 100);
      if (cut < w) ctx.drawImage(b.canvas, cut, 0, w - cut, h, cut, 0, w - cut, h);
      if (cut > 0 && cut < w) {
        const line = Math.max(1, w / 750);
        ctx.fillStyle = 'black';
        ctx.fillRect(cut - line * 1.5, 0, line * 3, h);
        ctx.fillStyle = 'white';
        ctx.fillRect(cut - line / 2, 0, line, h);
      }
    }
  } finally {
    ctx.restore();
  }
}

/** Keep portrait stills in a row. Use a double-width study below landscape stills. */
export function sheetLayout(w: number, h: number) {
  dimensions(w, h);
  const across = w <= h;
  const tw = across ? 520 : 756;
  const th = Math.min(1150, (tw * h) / w);
  const tileW = (th * w) / h;
  const tile = (x: number, y: number, s = 1) => ({
    x: x + ((tw - tileW) * s) / 2,
    y,
    w: tileW * s,
    h: th * s,
  });
  const tiles = across
    ? [tile(40, 200), tile(580, 200), tile(1120, 200)]
    : [tile(40, 200), tile(816, 200), tile(50, 280 + th, 2)];
  return {
    width: across ? 1680 : 1612,
    height: Math.ceil((across ? 200 + th : 280 + 3 * th) + 108),
    tiles,
  };
}

export function measure(mode: Mode, v: number) {
  return mode === 'blend' ? 'B opacity ' + v + '%' : 'A on left ' + v + '%';
}

export function lesson(a: Exposure, b: Exposure, mode: Mode, percent: number): HTMLCanvasElement {
  const { width: w, height: h } = a.canvas;
  const mixed = document.createElement('canvas');
  compare(surface(mixed, w, h), a, b, mode, percent);
  const { width, height, tiles } = sheetLayout(w, h);
  const canvas = document.createElement('canvas');
  const ctx = surface(canvas, width, height);
  ctx.fillStyle = 'white';
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = 'midnightblue';
  ctx.font = 'bold 48px sans-serif';
  ctx.fillText('Swing positions', 40, 68);
  ctx.font = '28px sans-serif';
  ctx.fillText(
    'B − A   ' + delta(a.time, b.time) + '     /     ' + measure(mode, percent),
    40,
    114,
  );
  const caption = (key: string, x: Exposure) => key + '   ' + x.time.toFixed(3) + ' s   ' + x.label;
  const captions = [caption('A', a), caption('B', b), mode === 'blend' ? 'Blend' : 'Wipe'];
  const pictures = [a.canvas, b.canvas, mixed];
  tiles.forEach(({ x, y, w: tw, h: th }, i) => {
    ctx.font = 'bold 27px sans-serif';
    ctx.fillText(captions[i], x, y - 21, tw);
    ctx.drawImage(pictures[i], x, y, tw, th);
  });
  ctx.font = '25px sans-serif';
  ctx.fillText(
    'Source images at player times. Different times may show the same frame. Use a fixed camera.',
    40,
    height - 39,
    width - 80,
  );
  return canvas;
}

/** Invert the centred object-contain layout, including portrait pillarboxing. */
export function wipePosition(
  box: Pick<DOMRect, 'left' | 'width' | 'height'>,
  w: number,
  h: number,
  x: number,
) {
  const visible = Math.min(box.width, (box.height * w) / h);
  const origin = box.left + (box.width - visible) / 2;
  return Math.min(100, Math.max(0, Math.round(((x - origin) / visible) * 100)));
}
