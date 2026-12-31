/**
 * Module names in this folder must differ by more than letter case (#18190).
 *
 * `./Foo` resolves `.ts` before `.tsx`, so on a case-insensitive filesystem
 * `foo.ts` loads in place of the component `Foo.tsx`.
 */
import { describe, expect, it } from "vitest";

function caseCollisions(paths: readonly string[]): string[][] {
  const spellings = new Map<string, Set<string>>();
  for (const path of paths) {
    const stem = path.replace(/\.tsx?$/, "");
    const key = stem.toLowerCase();
    spellings.set(key, (spellings.get(key) ?? new Set()).add(stem));
  }
  return [...spellings.values()]
    .filter((stems) => stems.size > 1)
    .map((stems) => [...stems]);
}

describe("analysis module names", () => {
  it("never differ only by letter case before the extension", () => {
    // Keys only: the glob is lazy, so no module is loaded.
    const paths = Object.keys(import.meta.glob("./*.{ts,tsx}"));

    expect(paths).not.toHaveLength(0);
    expect(caseCollisions(paths)).toEqual([]);
  });
});
