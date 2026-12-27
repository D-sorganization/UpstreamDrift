export const INK = ['#54dfd0', '#ffb36b'];
export const fmt = (n: number) => String(Number(n.toPrecision(5)));
export const suffix = (unit: string) => (unit === '1' ? '' : ` ${unit}`);
export const time = (n: number) => `${Number(n.toFixed(2))} ms`;
