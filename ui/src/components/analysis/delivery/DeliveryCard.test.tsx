import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { MemoryRouter } from 'react-router';
import { ImpactExplorerPage, IMPACT_EXPLORER_APP_URL } from '@/pages/ImpactExplorer';
import { ImpactParametersPanel } from '../ImpactParametersPanel';
import * as api from '@/api/impactParameters';

vi.mock('@/api/fetch', () => ({ apiFetch: vi.fn() }));

const query =
  'delivery=1&clubhead_speed=55.5&speed_unit=m%2Fs&heading_deg=90&hand=left' +
  '&club_path_deg=4&face_angle_deg=2&face_to_path_deg=-2&dynamic_loft_deg=11' +
  '&attack_angle_deg=-3&spin_loft_deg=14.2&event=peak_clubhead_speed';

function show(search = query, available = true) {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: available }));
  render(
    <MemoryRouter initialEntries={['/tools/impact-explorer?' + search]}>
      <ImpactExplorerPage />
    </MemoryRouter>,
  );
}
const figure = (name: string) => screen.getByRole('img', { name });
const reference = () => within(screen.getByRole('region', { name: 'Delivery reference' }));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('delivery card handoff', () => {
  it('labels the impact source and shows physical directions without modifying the provider', async () => {
    show();
    const product = await screen.findByTestId('impact-explorer-frame');
    expect(product).toHaveAttribute('src', IMPACT_EXPLORER_APP_URL);
    expect(product).toHaveAttribute('referrerpolicy', 'no-referrer');
    const card = reference();
    expect(card.getByText('55.5 m/s')).toBeInTheDocument();
    expect(card.getByText(/Peak speed estimate/)).toBeVisible();
    expect(card.getByText(/Left-handed · Target heading/)).toBeVisible();
    expect(card.getByText(/90°/)).toBeVisible();
    expect(card.getByText('14.2°')).toBeVisible();
    expect(figure('Overhead directions')).toBeVisible();
    expect(figure('Elevation angles')).toBeVisible();
    expect(card.getByText('4° left')).toBeVisible();
    expect(card.getByText('3° down')).toBeVisible();
    expect(card.getByText('11° up')).toBeVisible();
  });

  it('changes only the comparison aim and keeps the same loaded iframe when collapsed', async () => {
    show();
    const product = await screen.findByTestId('impact-explorer-frame');
    const input = screen.getByRole('slider', { name: 'Aim shift' });
    const top = figure('Overhead directions');
    const side = figure('Elevation angles');
    const original = top.innerHTML;
    const vertical = side.innerHTML;
    fireEvent.change(input, { target: { value: '3' } });
    expect(reference().getByText('7° left')).toBeVisible();
    expect(top.innerHTML).not.toBe(original);
    expect(side.innerHTML).toBe(vertical);
    expect(reference().getByText('14.2°')).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: 'Reset aim' }));
    expect(top.innerHTML).toBe(original);
    fireEvent.click(screen.getByRole('button', { name: 'Hide reference' }));
    expect(screen.queryByRole('slider')).toBeNull();
    expect(screen.getByTestId('impact-explorer-frame')).toBe(product);
    fireEvent.click(screen.getByRole('button', { name: 'Show reference' }));
    expect(figure('Overhead directions')).toBeVisible();
  });

  it('retains a useful reference when the optional provider is absent', async () => {
    show(query, false);
    await screen.findByText('Impact Explorer Web Bundle Is Not Built');
    expect(reference().getByText('4° left')).toBeVisible();
    expect(screen.queryByTestId('impact-explorer-frame')).toBeNull();
  });

  it('never assumes a golfer side, a zero angle or a provider input', async () => {
    show('delivery=1&club_path_deg=5&attack_angle_deg=90');
    await screen.findByTestId('impact-explorer-frame');
    expect(reference().getByText(/Handedness unknown/)).toBeVisible();
    expect(reference().getByRole('slider')).toBeDisabled();
    expect(figure('Overhead directions').querySelectorAll('[data-vector]')).toHaveLength(0);
    expect(reference().getByText(/outside manual range/i)).toBeVisible();
  });

  it('leaves ordinary navigation alone', async () => {
    show('path=2');
    await screen.findByTestId('impact-explorer-frame');
    expect(screen.queryByRole('region', { name: 'Delivery reference' })).toBeNull();
  });

  it('builds the reference from the returned card rather than the active controls', async () => {
    vi.spyOn(api, 'fetchImpactParameters').mockResolvedValue({
      units: 'mph',
      available: true,
      run_id: 'demo',
      frame: { handedness: 'left', target_dir: [0, -1, 0] },
      rows: [{ key: 'club_path_deg', label: 'Club path', unit: 'deg', value: 3 }],
    });
    render(
      <MemoryRouter>
        <ImpactParametersPanel runId="demo" />
      </MemoryRouter>,
    );
    const url = new URL(
      (await screen.findByRole('link')).getAttribute('href')!,
      'https://example.test',
    );
    expect(url.searchParams.get('hand')).toBe('left');
    expect(url.searchParams.get('delivery')).toBe('1');
  });
});
