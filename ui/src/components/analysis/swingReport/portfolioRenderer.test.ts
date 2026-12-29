import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { fireEvent, screen } from '@testing-library/react';
import { mountPortfolio } from '../../../../../src/shared/python/reporting/swing_report/portfolio.mjs';
import page from './fixtures/portfolioPage.json';

let root: HTMLElement;
let unmount: () => void;

const open = (name: RegExp) => fireEvent.click(screen.getByRole('link', { name }));

function mount(data: object = page, links = false) {
  unmount = mountPortfolio(root, data, { links });
}

beforeEach(() => {
  root = document.body.appendChild(document.createElement('div'));
});

afterEach(() => {
  unmount();
  root.remove();
  window.location.hash = '';
});

describe('portfolio hub', () => {
  it('links every swing and keeps the address of its host', () => {
    mount();
    const links = screen.getAllByRole('link').map((a) => a.getAttribute('href'));
    expect(links).toEqual(['#swing/swing-1', '#swing/swing-2']);
    open(/^Before/);
    expect(window.location.hash).toBe('');
    open(/Portfolio/);
    expect(screen.getByText('Swing Cards')).toBeVisible();
  });

  it('opens a swing from the address of the offline page', () => {
    window.location.hash = '#swing/swing-2';
    mount(page, true);
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('After');
  });

  it('shows the hub for an address it does not know', () => {
    window.location.hash = '#swing/%';
    mount(page, true);
    expect(screen.getByText('Swing Cards')).toBeVisible();
  });

  it('shows labels as text and removes everything on unmount', () => {
    const title = '<img src=x onerror=alert(1)>';
    mount({ ...page, title });
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent(title);
    expect(root.querySelector('img')).toBeNull();
    unmount();
    expect(root).toBeEmptyDOMElement();
  });
});

describe('swing page', () => {
  beforeEach(() => {
    mount();
    open(/^Before/);
  });

  it('shows the peak order in each sequence convention', () => {
    expect(screen.getByText('Peak Order: Consistent')).toBeVisible();
    const orders = [...root.querySelectorAll('.sp-orders li')].map((li) => li.textContent);
    expect(orders).toHaveLength(3);
    expect(orders).toContain('(d) Swing Plane (FSP Normal): Pelvis → Thorax → Lead Arm → Club');
  });

  it('lists every metric with its source, or the reason it is missing', () => {
    const name = 'Swing Plane (FSP Normal) · Club · Peak Speed';
    expect(screen.getByRole('row', { name: new RegExp(name.replace(/[()]/g, '\\$&')) })).toHaveTextContent(/deg\/s.*Measured/);
    const metrics = Object.keys(page.reports[0].report.manifest!.metrics).length;
    expect(screen.getAllByRole('rowheader')).toHaveLength(metrics + 2);
    open(/Portfolio/);
    open(/^After/);
    expect(screen.getAllByText('Not available: No flexible-shaft fit was supplied')).toHaveLength(2);
  });
});
