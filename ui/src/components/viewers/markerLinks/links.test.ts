import { expect, it } from "vitest";
import { changeLink, linksJson, readLinks } from "./links";

const source = [
  { name: "Grip", parent: null },
  { name: "__proto__", parent: "Grip" },
  { name: "Tip", parent: null },
];

it("connects by exact name and restores in destination order without changing the source", () => {
  const chain = changeLink(source, "Tip", "__proto__");
  expect(chain[2].parent).toBe("__proto__");
  expect(source[2].parent).toBeNull();
  expect(changeLink(chain, "Tip", null)).toEqual(source);
  expect(readLinks(linksJson(chain), [...source].reverse())).toEqual([...chain].reverse());
  expect(Object.keys(JSON.parse(linksJson(chain)))).toEqual(["schema_version", "joints"]);
});

it("rejects unknown ends and downstream parents", () => {
  const chain = changeLink(source, "Tip", "__proto__");
  expect(() => changeLink(chain, "tip", null)).toThrow(/marker/i);
  expect(() => changeLink(chain, "Tip", "tip")).toThrow(/joint name/);
  expect(() => changeLink(chain, "Tip", "Tip")).toThrow(/cycle/);
  expect(() => changeLink(chain, "Grip", "Tip")).toThrow(/cycle/);
});

const template = { schema_version: "marker-links/1", joints: source };

it.each([
  null, [], { ...template, extra: true }, { ...template, schema_version: "marker-links/2" },
  { ...template, joints: null }, { ...template, joints: source.slice(0, 2) },
  { ...template, joints: [...source, { name: "Extra", parent: null }] },
  { ...template, joints: [source[0], source[1], { name: "tip", parent: null }] },
  { ...template, joints: [source[0], source[1], source[1]] },
  { ...template, joints: [source[0], source[1], { name: "Tip", parent: "Tip" }] },
])("rejects invalid or mismatched templates (%#)", (input) => {
  expect(() => readLinks(JSON.stringify(input), source)).toThrow();
});
