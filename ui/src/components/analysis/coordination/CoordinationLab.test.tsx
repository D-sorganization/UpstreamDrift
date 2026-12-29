import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { CoordinationLab } from './CoordinationLab';
import { example } from './example.fixture';
import { exportRows } from './exportRows';
import { makePath, readReplay } from './trajectory';

function upload(side: string, value: unknown) {
  const input = screen.getByLabelText('Trial ' + side + ' JSON');
  const file = new File([JSON.stringify(value)], 'local-' + side + '.json');
  fireEvent.change(input, { target: { files: [file] } });
}

describe('local file review', () => {
  it('clears the affected selection on error, removes stale results and can recover', async () => {
    render(<CoordinationLab />);
    upload('A', example());
    expect(await screen.findByRole('button', { name: 'Play' })).toBeVisible();
    upload('B', example(0.3));
    expect(await screen.findByRole('group', { name: 'Trial B' })).toBeVisible();
    upload('B', {});
    expect(await screen.findByRole('alert')).toHaveTextContent(/downswing-turns/);
    expect(screen.queryByRole('group', { name: 'Trial B' })).toBeNull();
    upload('B', example());
    expect(await screen.findByRole('group', { name: 'Trial B' })).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: 'Remove B' }));
    expect(screen.queryByRole('group', { name: 'Trial B' })).toBeNull();
    upload('A', {});
    expect(await screen.findByRole('alert')).toBeVisible();
    expect(screen.queryByRole('button', { name: 'Play' })).toBeNull();
  });
  it('shows an accessible change action and ignores the previous slow read', async () => {
    render(<CoordinationLab />);
    const input = screen.getByLabelText('Trial A JSON');
    let finish: (text: string) => void = () => {};
    const pending = new Promise<string>((resolve) => {
      finish = resolve;
    });
    const file = { name: 'slow.json', size: 1, text: () => pending };
    fireEvent.change(input, { target: { files: [file] } });
    upload('A', example());
    expect(await screen.findByText('Replace A')).toBeVisible();
    await screen.findByRole('button', { name: 'Play' });
    finish('{}');
    await pending;
    expect(screen.getByText('local-A.json')).toBeVisible();
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('can explore an existing public capture or add it as a reference beside a local B', async () => {
    render(<CoordinationLab />);
    fireEvent.click(screen.getByRole('button', { name: 'Use driver as A' }));
    expect(screen.getByText(/Sample 397 /)).toBeVisible();
    expect(screen.getByText('51.3°')).toBeVisible();
    expect(screen.getByText(/single capture/i)).toBeVisible();
    expect(screen.queryByRole('button', { name: 'Use iron as A' })).toBeNull();
    upload('B', example());
    await screen.findByRole('group', { name: 'Trial B' });
    fireEvent.click(screen.getByRole('button', { name: 'Remove A' }));
    fireEvent.click(screen.getByRole('button', { name: 'Use iron as A' }));
    expect(screen.getByText(/Sample 394 /)).toBeVisible();
    expect(screen.getByText('45.8°')).toBeVisible();
    expect(screen.getByRole('group', { name: 'Trial B' })).toBeVisible();
  });

  it('refuses oversized files before reading them', async () => {
    render(<CoordinationLab />);
    const input = screen.getByLabelText('Trial A JSON');
    fireEvent.change(input, { target: { files: [new File([new ArrayBuffer(2097153)], 'large.json')] } });
    expect(await screen.findByRole('alert')).toHaveTextContent(/2 MiB/);
  });
  it('exports native sample rows with gaps, method name and no file-derived text', () => {
    const input = example();
    input.upper_trunk.degrees[2] = null;
    input.pelvis.points[0] = 'untrusted';
    const data = exportRows(makePath(readReplay(input), 'upper_trunk'), 'upper_trunk');
    const lines = data.trim().split(/\r?\n/);
    expect(lines).toHaveLength(6);
    expect(lines[0]).toContain('upper_trunk_deg');
    expect(lines[3].split(',')).toEqual(['102', '1.1', '100', '50', '8', '', '', '3']);
    expect(data).not.toContain('untrusted');
  });
});
