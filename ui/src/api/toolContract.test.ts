import { beforeEach, describe, expect, it, vi } from "vitest";
import { apiFetchParsed } from "./fetch";
import { fetchToolContract, parseToolContract, toolSections } from "./toolContract";
import { exampleContract, listContract, withValue } from "@/test/toolContractExample";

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
    ["list select without options", ["input_schema", "properties", "shape"], { type: "array", items: { type: "string" } }, /shape.*options/],
  ])("rejects %s", (_name, path, value, message) => {
    expect(() => parseToolContract(withValue(path, value))).toThrow(message);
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

  it("takes the options of a list input from its items (#17336)", () => {
    const [{ fields }] = toolSections(parseToolContract(listContract()));
    expect(fields.map((f) => [f.name, f.multiple, f.options.length, f.defaultValue])).toEqual([
      ["engines", true, 4, ["pendulum_stub"]],
      ["package", false, 3, "default"],
      ["checked", true, 13, undefined],
    ]);
  });

  it("follows a reference in the items of a list input", () => {
    const list = { type: "array", items: { $ref: "#/$defs/Club" } };
    const sections = toolSections(parseToolContract(withValue(["input_schema", "properties", "club"], list)));
    const club = sections[2].fields.find(({ name }) => name === "club");
    expect(club).toMatchObject({ control: "select", multiple: true, options: ["driver", "7-iron"] });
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
