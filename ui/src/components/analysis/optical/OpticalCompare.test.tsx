import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it } from 'vitest';
import { OpticalCompare } from './OpticalCompare';

afterEach(cleanup);

it('opens the local pair editor on demand and discards the draft on close', async () => {
  const { container } = render(<OpticalCompare />);
  const dialog = container.querySelector('dialog')!;
  dialog.showModal = () => dialog.setAttribute('open', '');
  dialog.close = () => {
    dialog.removeAttribute('open');
    fireEvent(dialog, new Event('close'));
  };
  expect(screen.queryByLabelText('Reference TRC')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Compare optical swings' }));
  expect(await screen.findByLabelText('Reference TRC')).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Close comparison' }));
  expect(screen.queryByLabelText('Reference TRC')).toBeNull();
});
