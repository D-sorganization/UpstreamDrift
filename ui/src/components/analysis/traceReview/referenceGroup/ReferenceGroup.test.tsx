import { fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { expect, it } from 'vitest';
import { parseClip } from '../traceSamples';
import { ReferenceGroup } from './ReferenceGroup';

function payload(n: number, gap = false) {
  return {
    times: [0, 1], events: { top: 0, impact: 1 },
    provenance: { source: 'optical', world_frame: 'lab', calibration_id: 'C1', convention: 'SI' },
    channels: {
      speed: { unit: 'm/s', frame: 'lab', definition: 'Grip speed', values: [gap ? null : n, n] },
    },
  };
}

function upload(...speeds: number[]) {
  const files = speeds.map((n) => new File([JSON.stringify(payload(n, n === 5))], 'clip.json'));
  fireEvent.change(screen.getByLabelText('Add One Golfer'), { target: { files } });
}

it('requires confirmation and updates support after event changes and removals', async () => {
  const user = userEvent.setup();
  const player = parseClip(payload(7));
  render(<ReferenceGroup player={player} />);
  await user.click(screen.getByRole('button', { name: 'Reference Group' }));
  upload(1, 2, 3);
  await screen.findByRole('button', { name: 'Remove Golfer 1' });
  upload(4);
  await screen.findByRole('button', { name: 'Remove Golfer 2' });
  upload(5);
  await screen.findByRole('button', { name: 'Remove Golfer 3' });
  expect(screen.queryByRole('img')).toBeNull();
  await user.click(screen.getByRole('checkbox'));
  expect(screen.getByRole('img')).toBeVisible();
  expect(screen.getByText('3 golfers · 5 of 5 swings')).toBeVisible();
  expect(screen.getByText(/Group median 4 m\/s/)).toBeVisible();
  await user.selectOptions(screen.getByLabelText('Group Event'), 'top');
  expect(screen.queryByRole('img')).toBeNull();
  expect(screen.getByText('2 golfers · 4 of 5 swings')).toBeVisible();
  expect(screen.getByText(/Gap/)).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Remove Golfer 1' }));
  expect(screen.getByText('1 golfer · 1 of 2 swings')).toBeVisible();
  await user.click(screen.getByRole('button', { name: 'Reference Group' }));
  await user.click(screen.getByRole('button', { name: 'Reference Group' }));
  expect(screen.queryByRole('button', { name: 'Remove Golfer 2' })).toBeNull();
});

it('explains duplicates and never leaves half a golfer in the group', async () => {
  render(<ReferenceGroup player={parseClip(payload(7))} />);
  fireEvent.click(screen.getByRole('button', { name: 'Reference Group' }));
  upload(5, 7);
  expect(await screen.findByRole('alert')).toHaveTextContent(/Duplicate/);
  expect(screen.queryByRole('button', { name: /Remove Golfer/ })).toBeNull();
});
