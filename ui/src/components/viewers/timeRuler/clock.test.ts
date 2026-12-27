import { expect, it } from "vitest";
import { clock, offsetText } from "./clock";

it("uses capture time, with the earlier sample on either side of a half-frame tie", () => {
  const scale = clock(1, 9, 5, 29.97);
  const half = 500 / 29.97;
  expect(scale.frameAt(-half)).toBe(4);
  expect(scale.frameAt(half)).toBe(5);
  expect(scale.frameAt(half + 0.00001)).toBe(6);
  expect(scale.frameAt(-half + 0.00001)).toBe(5);
  expect(scale.frameAt(scale.ms(1))).toBe(1);
  expect(scale.frameAt(scale.ms(9))).toBe(9);
  expect(scale.frameAt(scale.ms(1) - 0.001)).toBeNull();
  expect(scale.frameAt(scale.ms(9) + 0.001)).toBeNull();
  expect(offsetText(scale.ms(6))).toBe("+33.37 ms");
  expect(offsetText(scale.ms(5))).toBe("0 ms");
  expect(offsetText(scale.ms(4))).toBe("−33.37 ms");
});

it("separates an external zero from the range and bounds the number of ticks", () => {
  const scale = clock(7, 300007, 4, 2000);
  expect(scale.frameAt(0)).toBeNull();
  expect(scale.frameAt(1.5)).toBe(7);
  expect(scale.ticks.length).toBeLessThanOrEqual(21);
  expect(scale.ticks.every((i) => i >= 7 && i <= 300007)).toBe(true);
  expect(clock(2, 22, 10, 50).ticks).toContain(10);
  expect(scale.frameAt(NaN)).toBeNull();
});

it("rejects empty ranges, fractional markers and unusable capture rates", () => {
  expect(() => clock(0, 0, 0, 50)).toThrow();
  expect(() => clock(3, 2, 1, 30)).toThrow();
  expect(() => clock(0, 1, 0.2, 30)).toThrow();
  for (const rate of [0, -1, Infinity, Number.MIN_VALUE])
    expect(() => clock(0, 1, 0, rate)).toThrow();
});
