import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, it, expect } from 'vitest';
import { MarkerStage } from './MarkerStage';
import body from './body.json';

afterEach(cleanup);
const sample = (name: string, x: number, confidence = 1) => ({
  name,
  position: [x, 1, 2],
  confidence,
  parent: null,
});
function view(x: number) {
  return (
    <MarkerStage joints={[sample('Near', x), sample('Far', x + 2, 0.45), sample('Gap', 0, 0)]}>
      {({ fit, points }) => (
        <div data-testid="projection">
          {fit?.center.join('/') ?? 'original'} · {points.length}
        </div>
      )}
    </MarkerStage>
  );
}
it('holds a frame through movement until a coach refits or switches axes', () => {
  const { rerender } = render(view(11));
  const check = (value: string) =>
    expect(screen.getByTestId('projection')).toHaveTextContent(value);
  check('12/1/2 · 2');
  rerender(view(12));
  check('12/1/2 · 2');
  fireEvent.click(screen.getByText('View settings'));
  fireEvent.click(screen.getByRole('button', { name: 'Fit frame' }));
  check('13/1/2 · 2');
  fireEvent.change(screen.getByLabelText('Axes'), { target: { value: 'xz' } });
  check('13/2/-1 · 2');
  fireEvent.change(screen.getByLabelText('Minimum confidence'), { target: { value: 50 } });
  check('13/2/-1 · 1');
  fireEvent.click(screen.getByLabelText('Original framing'));
  check('original · 1');
});
it('discloses body scope, missing markers and returns to all observations', () => {
  const names = [...new Set(body.flatMap(([a, b]) => [a, b]))];
  const data = names.map((name, i) => sample(name, i, i === 0 ? 0 : 1));
  render(
    <MarkerStage joints={[...data, sample('Lab', 99)]}>
      {({ edges }) => <span>{edges.length} links</span>}
    </MarkerStage>,
  );
  fireEvent.click(screen.getByText('View settings'));
  fireEvent.click(screen.getByLabelText('Body markers only'));
  expect(screen.getByText('27 of 29 shown')).toBeVisible();
  expect(screen.getByText('23 links')).toBeVisible();
  fireEvent.click(screen.getByLabelText('Body markers only'));
  expect(screen.getByText('28 of 29 shown')).toBeVisible();
  expect(screen.getByText('0 links')).toBeVisible();
});

it('refits the incoming recording after a delayed first observation', () => {
  const old = [sample('A', 1)];
  const stage = (source: string, joints: typeof old) => (
    <MarkerStage source={source} joints={joints}>
      {({ fit }) => <span>{fit?.center[0]} centre</span>}
    </MarkerStage>
  );
  const { rerender } = render(stage('Driver', old));
  rerender(stage('Iron', old));
  rerender(stage('Iron', [sample('A', 10)]));
  expect(screen.getByText('10 centre')).toBeVisible();
  rerender(stage('Iron', [sample('A', 11)]));
  expect(screen.getByText('10 centre')).toBeVisible();
});
