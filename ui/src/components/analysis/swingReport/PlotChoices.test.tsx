import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import * as api from '@/api/swingReport';
import { SwingReportDialog } from './SwingReportDialog';
import view from './fixtures/validFullView.json';

const schema = 'upstreamdrift.plot-choices.v1';
const path = 'clubhead_path';
const speed = 'clubhead_speed_ts';
const report = { report_id: view.report_id, schema_version: '1.0.0' };
const preset = JSON.stringify({ schema, plots: [path, 'face_angle_ts'] });
const checkbox = (id: string) => screen.getByTestId('swing-report-plot-' + id);
const button = (name: string) => screen.getByRole('button', { name });

async function setup(data: api.SwingReportViewResponse = view) {
  const download = vi.fn();
  vi.spyOn(api, 'fetchSwingReportView').mockResolvedValue(data);
  const tree = render(<SwingReportDialog report={report} download={download} />);
  await screen.findByLabelText('Full Report');
  return { download, tree };
}

function choose(text: string) {
  const file = new File([text], 'choices.json', { type: 'application/json' });
  fireEvent.change(screen.getByLabelText('Review Plot Choices'), { target: { files: [file] } });
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe('portable swing choices', () => {
  it('writes only the active canonical keys, even with native IDs', async () => {
    const alias = 'clubhead_speed_plot';
    const { download } = await setup({
      ...view, default_custom_ids: [alias], plot_choice_keys: { [alias]: speed },
      rows: [{ ...view.rows[0], plot_id: alias, title: 'Private title' }],
    });
    fireEvent.click(button('Save Plot Choices'));
    expect(download).toHaveBeenCalledWith(expect.any(Blob), 'plot-choices.json');
    const reader = new FileReader();
    const content = new Promise((resolve) => { reader.onload = () => resolve(reader.result); });
    reader.readAsText(download.mock.calls[0][0]);
    expect(JSON.parse(String(await content))).toEqual({ schema, plots: [speed] });
  });

  it('requires confirmation, respects withheld rows and never exports on apply', async () => {
    const { download } = await setup();
    const exportReport = vi.spyOn(api, 'exportSwingReport');
    choose(preset);
    await screen.findByText(/Unavailable here.*Face Angle/);
    expect(checkbox(speed)).toBeChecked();
    fireEvent.click(button('Cancel'));
    expect(screen.getByLabelText('Full Report')).toBeChecked();
    choose(preset);
    fireEvent.click(await screen.findByRole('button', { name: 'Apply Choices' }));
    expect(checkbox(path)).toBeChecked();
    expect(checkbox(speed)).not.toBeChecked();
    expect(checkbox('face_angle_ts')).toBeDisabled();
    expect(screen.queryByRole('button', { name: 'Apply Choices' })).toBeNull();
    expect(download).not.toHaveBeenCalled();
    expect(exportReport).not.toHaveBeenCalled();
  });

  it.each([
    '{}', ' '.repeat(4097), JSON.stringify({ schema, plots: [speed, speed] }),
    JSON.stringify({ schema, plots: ['__proto__'] }),
    JSON.stringify({ schema, plots: [path], name: 'unexpected' }),
    '{"plots":[],"plots":["clubhead_path"],"schema":"upstreamdrift.plot-choices.v1"}',
  ])('rejects invalid files without changing mode (%#)', async (text) => {
    await setup();
    choose(text);
    await screen.findByRole('alert');
    expect(screen.queryByRole('button', { name: 'Apply Choices' })).toBeNull();
    expect(screen.getByLabelText('Full Report')).toBeChecked();
  });

  it('keeps the keyboard beside the choices while reading, cancelling and applying', async () => {
    await setup();
    const review = button('Review Plot Choices');
    review.focus();
    choose(preset);
    // A disabled button drops focus to the page in a real browser.
    expect(review).toBeEnabled();
    const cancel = await screen.findByRole('button', { name: 'Cancel' });
    cancel.focus();
    fireEvent.click(cancel);
    expect(review).toHaveFocus();
    choose(preset);
    const applyChoices = await screen.findByRole('button', { name: 'Apply Choices' });
    applyChoices.focus();
    fireEvent.click(applyChoices);
    expect(review).toHaveFocus();
  });

  it('announces a preview from a region that is already on the page', async () => {
    await setup();
    const region = screen.getByTestId('plot-choices-preview');
    expect(region).toHaveAttribute('aria-live', 'polite');
    choose(preset);
    await screen.findByText(/Unavailable here.*Face Angle/);
    expect(region).toHaveTextContent('Face Angle');
  });

  it('leaves no-match files and missing metadata harmless', async () => {
    await setup();
    choose(JSON.stringify({ schema, plots: ['face_angle_ts'] }));
    await screen.findByText(/Unavailable here.*Face Angle/);
    expect(screen.queryByRole('button', { name: 'Apply Choices' })).toBeNull();
    expect(screen.getByLabelText('Full Report')).toBeChecked();
  });

  it('refuses a server mapping that could leak an arbitrary report ID', async () => {
    await setup({ ...view, plot_choice_keys: { [speed]: 'Private-Player' } });
    expect(screen.queryByLabelText('Review Plot Choices')).toBeNull();
    expect(checkbox(path)).toBeChecked();
  });

  it('clears the preview when a different report is opened', async () => {
    const { tree } = await setup();
    choose(preset);
    await screen.findByText(/Unavailable here.*Face Angle/);
    vi.mocked(api.fetchSwingReportView).mockResolvedValue({ ...view, report_id: 'next' });
    tree.rerender(<SwingReportDialog report={{ ...report, report_id: 'next' }} />);
    await screen.findByLabelText('Full Report');
    expect(screen.queryByRole('button', { name: 'Apply Choices' })).toBeNull();
  });

  it('leaves existing controls available for an older server', async () => {
    await setup({ ...view, plot_choice_keys: undefined });
    expect(screen.queryByLabelText('Review Plot Choices')).toBeNull();
    expect(checkbox(path)).toBeChecked();
  });
});
