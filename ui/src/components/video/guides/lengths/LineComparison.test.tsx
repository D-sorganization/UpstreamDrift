import { fireEvent, render, screen, within } from '@testing-library/react';
import { expect, it } from 'vitest';
import type { Mark } from '../marks';
import { LineComparison } from './LineComparison';
import { installDialogStub } from './testDialog';

installDialogStub();

function line(pixels: number): Mark {
  return {
    tool: 'Line',
    colour: 'gold',
    points: [
      [10, 10],
      [10, 10 + pixels],
    ],
  };
}
const marks: Mark[] = [line(100), { ...line(5), tool: 'Circle' }, line(50), line(3)];
function setup() {
  render(<LineComparison marks={marks} />);
  fireEvent.click(screen.getByText('Compare Lengths'));
}
function enter(name: string, value: string) {
  fireEvent.change(screen.getByLabelText(name), { target: { value } });
}
const confirm = () => screen.getByRole('checkbox', { name: /same plane/i });
it('offers distinct numbered lines only and keeps both selections usable on a swap', () => {
  const view = render(<LineComparison marks={marks.slice(0, 2)} />);
  expect(screen.queryByText('Compare Lengths')).toBeNull();
  view.unmount();
  setup();
  expect(within(screen.getByLabelText('Reference')).getAllByRole('option')).toHaveLength(3);
  expect(screen.getByText('50%')).toBeVisible();
  expect(screen.getByText(/44.2% to 56.3%/)).toBeVisible();
  enter('Reference', '3');
  expect(screen.getByLabelText('Compare')).toHaveValue('1');
  expect(screen.getByText('200%')).toBeVisible();
});
it('requires a plane check and an explicit positive reference before showing scaled results', () => {
  setup();
  expect(screen.queryByLabelText('Known length')).toBeNull();
  fireEvent.click(confirm());
  expect(screen.getByText(/positive length/)).toBeVisible();
  enter('Known length', '30,5');
  expect(screen.getByText('15.25 cm')).toBeVisible();
  enter('Known length', '0');
  expect(screen.queryByText('15.25 cm')).toBeNull();
  enter('Known length', '30');
  enter('Unit', 'in');
  expect(screen.getByLabelText('Known length')).toHaveValue('');
  enter('Known length', '12');
  expect(screen.getByText('6 in')).toBeVisible();
  enter('Compare', '4');
  expect(confirm()).not.toBeChecked();
  expect(screen.queryByText('6 in')).toBeNull();
  fireEvent.click(confirm());
  expect(screen.getByLabelText('Known length')).toHaveValue('');
  enter('Reference', '3');
  expect(confirm()).not.toBeChecked();
});
it('withdraws results for invalid tolerances and an unresolved denominator', () => {
  setup();
  enter('Endpoint radius (px)', '');
  expect(screen.queryByText('50%')).toBeNull();
  expect(screen.getByText(/nonnegative/)).toBeVisible();
  enter('Endpoint radius (px)', '50');
  expect(screen.getByText(/longer reference/)).toBeVisible();
  enter('Endpoint radius (px)', '0');
  expect(screen.getByText('50%')).toBeVisible();
  enter('Compare', '4');
  enter('Endpoint radius (px)', '2');
  expect(screen.getByText(/0% to 7.3%/)).toBeVisible();
});

it('distinguishes a clear ordering from a difference inside the placement range', () => {
  setup();
  expect(screen.getByText(/shorter throughout/i)).toBeVisible();
  enter('Endpoint radius (px)', '12.5');
  expect(screen.getByText(/equal lengths possible/i)).toBeVisible();
  enter('Reference', '3');
  enter('Endpoint radius (px)', '1');
  expect(screen.getByText(/longer throughout/i)).toBeVisible();
});

it('keeps the pair and radius in a phone-sized dialog until the guides change', () => {
  setup();
  const dialog = () => screen.queryByRole('dialog', { name: 'Compare lengths' });
  expect(dialog()).toBeVisible();
  enter('Endpoint radius (px)', '6');
  enter('Reference', '3');
  fireEvent.click(screen.getByRole('button', { name: 'Close' }));
  expect(dialog()).toBeNull();
  fireEvent.click(screen.getByText('Compare Lengths'));
  expect(screen.getByLabelText('Reference')).toHaveValue('3');
  expect(screen.getByLabelText('Endpoint radius (px)')).toHaveValue('6');
});
it('does not present rounded equality when the ordering is decisive', () => {
  render(<LineComparison marks={[line(12000), line(11999)]} />);
  fireEvent.click(screen.getByText('Compare Lengths'));
  enter('Endpoint radius (px)', '0');
  expect(screen.getByText(/shorter throughout/i)).toBeVisible();
  expect(screen.queryByText('100%')).toBeNull();
  expect(screen.getByText('99.992%')).toBeVisible();
});

it('uses enough digits to distinguish small lengths in metres and names both lines', () => {
  setup();
  expect(screen.getByText('Line 3 relative to Line 1')).toBeVisible();
  fireEvent.click(confirm());
  enter('Unit', 'm');
  enter('Known length', '0.025');
  expect(screen.getByText('0.0125 m')).toBeVisible();
  expect(screen.getByText('Line 3 in this plane')).toBeVisible();
});
