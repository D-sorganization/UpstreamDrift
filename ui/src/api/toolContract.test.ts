import { beforeEach, describe, expect, it, vi } from "vitest";
import { apiFetchParsed } from "./fetch";
import { fetchToolContract, parseToolContract, toolSections } from "./toolContract";
import {
  SERVED_ARRAY_SELECTS,
  arraySelectContract,
  exampleContract,
  withValue,
} from "@/test/toolContractExample";

vi.mock("./fetch", async (original) => ({
  ...(await original<typeof import("./fetch")>()),
  apiFetchParsed: vi.fn(),
}));

const SEED = ["ui_hints", "fields", "seed"];

describe("parseToolContract (#17283)", () => {
  it("accepts the example document", () => {
    expect(parseToolContract(exampleContract())).toEqual(exampleContract());
  });

  it.each<[string, (string | number)[], unknown, RegExp]>([
    ["unknown version", ["schema_version"], 2, /schema_version/],
    ["unknown key", ["surprise"], 1, /surprise/],
    ["blank tool id", ["tool_id"], " ", /tool_id/],
    ["blank title", ["title"], "", /title/],
    ["non-object input", ["input_schema", "type"], "array", /input_schema\.type/],
    ["missing properties", ["input_schema", "properties"], [], /properties/],
    ["absent required", ["input_schema", "required"], ["ghost"], /ghost/],
    ["unknown control", [...SEED, "control"], "dial", /seed\.control/],
    ["negative order", [...SEED, "order"], -1, /seed\.order/],
    ["fractional order", [...SEED, "order"], 0.5, /seed\.order/],
    ["blank unit", [...SEED, "unit"], " ", /seed\.unit/],
    ["unknown group", [...SEED, "group"], "nowhere", /nowhere/],
    ["repeated order", ["ui_hints", "fields", "shots", "order"], 0, /order 0/],
    ["hint without input", ["ui_hints", "fields", "ghost"], { control: "text", order: 9 }, /ghost/],
    ["repeated group", ["ui_hints", "groups", 1, "id"], "pattern", /duplicate.*pattern/],
    ["unknown viewer", ["results", 1, "viewer"], "hologram", /results\[1\]\.viewer/],
    ["repeated result", ["results", 1, "kind"], "dispersion", /duplicate.*dispersion/],
    ["select without options", ["input_schema", "properties", "shape"], { type: "string" }, /shape.*options/],
  ])("rejects %s", (_name, path, value, message) => {
    expect(() => parseToolContract(withValue(path, value))).toThrow(message);
  });
});

describe("multi-choice select inputs (#17336)", () => {
  const onlyField = (raw: unknown) =>
    toolSections(parseToolContract(raw)).flatMap(({ fields }) => fields)[0];

  it.each(Object.keys(SERVED_ARRAY_SELECTS) as (keyof typeof SERVED_ARRAY_SELECTS)[])(
    "resolves the served %s list to one multi-choice select",
    (key) => {
      const { name, property, hint } = SERVED_ARRAY_SELECTS[key];
      const field = onlyField(arraySelectContract(key));
      expect(field.name).toBe(name);
      expect(field.label).toBe(property.title);
      expect(field.control).toBe(hint.control);
      expect(field.multiple).toBe(true);
      expect(field.options).toEqual([...property.items.enum]);
      expect(field.defaultValue).toEqual("default" in property ? property.default : undefined);
    },
  );

  it("preselects the served default list", () => {
    expect(onlyField(arraySelectContract("engines")).defaultValue).toEqual(["pendulum_stub"]);
  });

  it("keeps a single-choice select single, with its enum options", () => {
    const shape = toolSections(parseToolContract(exampleContract()))
      .flatMap(({ fields }) => fields)
      .find(({ name }) => name === "shape");
    expect(shape).toMatchObject({ control: "select", multiple: false, options: ["straight", "draw", "fade"] });
  });

  it("follows a reference in the items of a list input", () => {
    const list = { type: "array", items: { $ref: "#/$defs/Club" } };
    const sections = toolSections(parseToolContract(withValue(["input_schema", "properties", "club"], list)));
    const club = sections[2].fields.find(({ name }) => name === "club");
    expect(club).toMatchObject({ control: "select", multiple: true, options: ["driver", "7-iron"] });
  });

  it("still refuses a select with neither enum nor items.enum", () => {
    const empty = withValue(["input_schema", "properties", "shape"], {
      type: "array",
      title: "Shape",
      items: { type: "string" },
    });
    expect(() => parseToolContract(empty)).toThrow(/shape.*options/);
  });
});

describe("toolSections", () => {
  it("follows group order, then field order, with unhinted inputs last", () => {
    const sections = toolSections(parseToolContract(exampleContract()));
    expect(sections.map(({ title, fields }) => [title, fields.map((f) => f.name)])).toEqual([
      ["Pattern", ["shape", "shots", "face_sd", "path_sd"]],
      ["Advanced", ["seed", "wind", "mirror", "shot_file"]],
      ["Other Inputs", ["label", "club", "notes"]],
    ]);
  });
});

describe("fetchToolContract", () => {
  const serve = (body: unknown) =>
    vi.mocked(apiFetchParsed).mockImplementation(async (_path, parse) => parse(body));
  beforeEach(() => {
    vi.mocked(apiFetchParsed).mockReset();
  });

  it("requests the encoded tool id", async () => {
    serve({ ...exampleContract(), tool_id: "a/b" });
    await fetchToolContract("a/b");
    expect(vi.mocked(apiFetchParsed).mock.calls[0][0]).toBe("/api/v1/tool-contracts/a%2Fb");
  });

  it("rejects a contract served for another tool", async () => {
    serve(exampleContract());
    await expect(fetchToolContract("other")).rejects.toThrow(/other/);
  });
});
