import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { CoordinationViewer } from './CoordinationViewer';
import { readReplay } from './trajectory';
import { example } from './example.fixture';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});
const trial = (side: string) => within(screen.getByRole('group', { name: 'Trial ' + side }));
const button = (name: string) => screen.getByRole('button', { name });
const seek = (value: number) =>
  fireEvent.change(screen.getByRole('slider', { name: 'Review position' }), { target: { value } });
const first = readReplay(example());

describe('downswing playback', () => {
  it('synchronizes both curves, values and sample controls to the two independent clocks', () => {
    render(<CoordinationViewer a={first} b={readReplay(example(0.4))} />);
    expect(screen.getByRole('img', { name: 'Pelvis versus upper trunk' })).toBeInTheDocument();
    const timeline = screen.getByRole('img', { name: 'Separation over time' });
    seek(250);
    expect(trial('A').getByText(/Sample 102/)).toBeInTheDocument();
    expect(trial('B').getByText(/Sample 101/)).toBeInTheDocument();
    expect(trial('B').getByText('57.0°')).toBeInTheDocument();
    expect(timeline.querySelectorAll('[data-cursor]')).toHaveLength(2);
    expect(screen.getByText(/B − A.*\+1.0°/)).toBeInTheDocument();
    seek(700);
    expect(trial('A').getByText(/Outside/)).toBeInTheDocument();
    expect(timeline.querySelectorAll('[data-cursor]')).toHaveLength(1);
    fireEvent.click(button('Previous A sample'));
    expect(trial('A').getByText(/Sample 104/)).toBeInTheDocument();
    fireEvent.click(button('Downswing %'));
    seek(500);
    expect(trial('B').getByText(/Sample 102/)).toBeInTheDocument();
    expect(screen.getByRole('img', { name: 'Separation over downswing progress' })).toBeInTheDocument();
    fireEvent.click(button('Shoulder girdle'));
    seek(500);
    expect(trial('B').getByText('72.0°')).toBeInTheDocument();
    expect(screen.getByText(/B − A.*0.0°/)).toBeInTheDocument();
  });

  it('withholds a mismatched overlay without hiding the usable reference', () => {
    const b = example();
    b.shoulder_girdle.points = ['LShoulderTop', 'RShoulderTop'];
    render(<CoordinationViewer a={first} b={readReplay(b)} />);
    fireEvent.click(button('Shoulder girdle'));
    expect(screen.getByText(/landmarks differ/i)).toBeInTheDocument();
    expect(screen.queryByRole('group', { name: 'Trial B' })).toBeNull();
    expect(trial('A').getByText('64.0°')).toBeInTheDocument();
    expect(screen.queryByText(/B − A/)).toBeNull();
  });

  it('keeps gaps distinct from zero and shows missing club marker support separately', () => {
    const a = example();
    a.pelvis.degrees[1] = null;
    a.club_support[2] = 0;
    render(<CoordinationViewer a={readReplay(a)} />);
    fireEvent.click(button('Next A sample'));
    expect(screen.getByText(/No paired angles/)).toBeInTheDocument();
    expect(document.querySelectorAll('[data-cursor]')).toHaveLength(0);
    fireEvent.click(button('Next A sample'));
    expect(screen.getByText(/Club markers 0 of 3/)).toBeInTheDocument();
    expect(trial('A').getByText('56.0°')).toBeInTheDocument();
    expect(document.querySelectorAll('[data-cursor]')).toHaveLength(2);
  });

  it('starts paused, honors the rate and stops on the final sample', () => {
    let tick: FrameRequestCallback = () => {};
    vi.stubGlobal(
      'requestAnimationFrame',
      vi.fn((fn: FrameRequestCallback) => {
        tick = fn;
        return 7;
      }),
    );
    vi.stubGlobal('cancelAnimationFrame', vi.fn());
    vi.spyOn(performance, 'now').mockReturnValue(100);
    render(<CoordinationViewer a={first} />);
    expect(button('Play')).toBeEnabled();
    fireEvent.change(screen.getByLabelText('Playback speed'), { target: { value: '0.5' } });
    fireEvent.click(button('Play'));
    act(() => tick(300));
    expect(trial('A').getByText(/Sample 102/)).toBeInTheDocument();
    act(() => tick(550));
    expect(trial('A').getByText(/Sample 104/)).toBeInTheDocument();
    expect(button('Play')).toBeEnabled();
    fireEvent.click(screen.getByLabelText('Repeat'));
    fireEvent.click(button('Play'));
    act(() => tick(600));
    expect(trial('A').getByText(/Sample 101/)).toBeInTheDocument();
    fireEvent.click(button('Next A sample'));
    expect(button('Play')).toBeEnabled();
    expect(cancelAnimationFrame).toHaveBeenCalledWith(7);
  });
});
