import { afterEach, describe, it, expect } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import { parseTrc } from './trc';
import { fileText } from './optical.fixture';
import { register, sample } from './stance';
import { OpticalScene } from './OpticalScene';

afterEach(cleanup);

const clip = register(parseTrc(fileText()), 'z', 0);
const base = {
  a: clip,
  b: clip,
  poseA: sample(clip, 0, 0, false),
  poseB: sample(clip, 0, 0.01, false),
  yaw: 0,
  pitch: 0,
  marker: 'LWristTop',
  opacity: 0.6,
  paired: false,
};
describe('optical comparison display', () => {
  it('shows both positions with a common metric scale and fixed camera when scrubbing', () => {
    const view = render(<OpticalScene {...base} />);
    const scene = screen.getByRole('img', { name: /Overlay/ });
    const point = scene.querySelector('[data-focus="A"]')!;
    expect(point.getAttribute('cy')).toBe(scene.querySelector('[data-focus="B"]')?.getAttribute('cy'));
    expect(point.getAttribute('cx')).not.toBe(
      scene.querySelector('[data-focus="B"]')?.getAttribute('cx'),
    );
    const x = point.getAttribute('cx');
    view.rerender(<OpticalScene {...base} poseB={sample(clip, 0, 0.02, false)} />);
    expect(point.getAttribute('cx')).toEqual(x);
    expect(scene.querySelector('[data-separation]')).not.toBeNull();
  });
  it('keeps separate panes matched and suppresses a missing marker without drawing a false connection', () => {
    const b = register(parseTrc(fileText()), 'z', 0);
    b.frames[1].points[2] = null;
    const view = render(<OpticalScene {...base} b={b} poseB={sample(b, 0, 0.01, false)} />);
    expect(view.container.querySelector('[data-separation]')).toBeNull();
    expect(view.container.querySelector('[data-focus="B"]')).toBeNull();
    view.rerender(<OpticalScene {...base} paired />);
    const [aScene, bScene] = screen.getAllByRole('img');
    expect(aScene.getAttribute('viewBox')).toEqual(bScene.getAttribute('viewBox'));
    expect(aScene.getAttribute('aria-label')).toMatch(/Reference/);
    expect(bScene.getAttribute('aria-label')).toMatch(/Player/);
  });
  it('omits the full club segment across a gap and draws the shaft only with both marker clusters', () => {
    const source = parseTrc(fileText());
    for (const group of [2, 3]) {
      for (let k = 1; k <= 3; k++) {
        source.names.push('Marker_' + group + ':' + group + ':' + k);
        source.frames.forEach((f) => f.points.push([group * 0.2, k * 0.01, 0.3]));
      }
    }
    source.frames[1].points[4] = null;
    source.names.push('RWristTop', 'HeadTop', 'HeadFront', 'HeadSide');
    source.frames.forEach((f) =>
      f.points.push([0.1, 0.2, 0.3], [0, 0, 1.6], [0, 0.1, 1.5], [0.1, 0, 1.5]),
    );
    source.frames[1].points[10] = null;
    const a = register(source, 'z', 0);
    const { container } = render(
      <OpticalScene
        {...base}
        a={a}
        b={a}
        poseA={sample(a, 0, 0, false)}
        poseB={sample(a, 0, 0.01, false)}
      />,
    );
    expect(container.querySelectorAll('[data-shaft]')).toHaveLength(1);
    expect(container.querySelectorAll('[data-head]')).toHaveLength(1);
    expect(container.querySelectorAll('[data-wrist-guide]')).toHaveLength(2);
    expect(container.innerHTML).not.toMatch(/NaN|Infinity/);
  });
});
