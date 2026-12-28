export const fmt = (n: number) => String(Number(n.toPrecision(5)));
export const suffix = (unit: string) => (unit === '1' ? '' : ` ${unit}`);
