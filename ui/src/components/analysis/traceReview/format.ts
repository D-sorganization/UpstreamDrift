export const INK = ['#54dfd0', '#ffb36b'];
export const fmt = (n: number) => String(Number(n.toPrecision(5)));
export const suffix = (unit: string) => (unit === '1' ? '' : ` ${unit}`);
export const time = (n: number) => `${Number(n.toFixed(2))} ms`;
export const field = 'flex min-w-0 flex-1 flex-col gap-1';
export const title = (key: string) =>
  key.replace(/_/g, ' ').replace(/\b[a-z]/g, (letter) => letter.toUpperCase());
