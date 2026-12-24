/** Tests for the strict tool contract parser and its fetch (#17283). */

import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiHttpError } from "./fetch";
import {
  fetchToolContract,
  orderedFields,
  parseToolContract,
  UnknownToolError,
} from "./toolContract";

const FIELD = { control: "number", unit: "m/s", group: "setup", order: 0 };
const RESULT = {
  kind: "report",
  media_type: "application/json",
  viewer: "report_preview",
  title: "Report",
};

/** A valid contract document, as untyped JSON so that tests can break it. */
function contract() {
  return {
    schema_version: 1,
    tool_id: "demo",
    title: "Demo Tool",
    input_schema: {
      type: "object",
      title: "DemoChoice",
      properties: {
        zeta: { type: "string" },
        alpha: { type: "string" },
        loose: { type: "string" },
        speed: { type: "number", title: "Speed" },
        mass: { type: "number" },
        shaft: { type: "string" },
      },
      required: ["speed"],
    },
    ui_hints: {
      groups: [
        { id: "setup", title: "Setup" },
        { id: "club", title: "Club" },
      ],
      fields: {
        loose: { control: "text", order: 0 },
        shaft: { control: "text", group: "club", order: 0 },
        mass: { ...FIELD, order: 7, help: "Player mass." },
        speed: { ...FIELD, order: 2 },
      },
    },
    results: [{ ...RESULT }],
  };
}

/** The contract with the value at `path` replaced; `undefined` removes it. */
function broken(path: string, value: unknown): unknown {
  const document = contract();
  const keys = path.split(".");
  const last = keys.pop()!;
  const parent = keys.reduce<Record<string, unknown>>(
    (node, key) => node[key] as Record<string, unknown>,
    document,
  );
  parent[last] = value;
  return JSON.parse(JSON.stringify(document));
}

describe("parseToolContract", () => {
  it("returns a valid document unchanged in content", () => {
    expect(parseToolContract(contract())).toMatchObject(contract());
  });

  it("applies the schema defaults of omitted hints", () => {
    const bare = parseToolContract(broken("ui_hints", {}));
    expect(bare.ui_hints).toEqual({ groups: [], fields: {} });
  });

  it.each<[string, unknown, string]>([
    ["schema_version", 2, "schema_version"],
    ["schema_version", "1", "schema_version"],
    ["tool_id", " ", "tool_id"],
    ["title", undefined, "title"],
    ["extra", 1, "extra"],
    ["input_schema", [], "input_schema"],
    ["input_schema.type", "array", "input_schema.type"],
    ["input_schema.properties", undefined, "input_schema.properties"],
    ["input_schema.properties.mass", 3, "input_schema.properties.mass"],
    ["input_schema.required", "speed", "input_schema.required"],
    ["input_schema.required", ["nope"], "input_schema.required[0]"],
    ["ui_hints.layout", {}, "ui_hints.layout"],
    ["ui_hints.groups", null, "ui_hints.groups"],
    ["ui_hints.groups.0.icon", "x", "ui_hints.groups[0].icon"],
    ["ui_hints.groups.1.id", "setup", "ui_hints.groups[1].id"],
    ["ui_hints.fields.mass.control", "dial", "ui_hints.fields.mass.control"],
    [
      "ui_hints.fields.mass.control",
      "toString",
      "ui_hints.fields.mass.control",
    ],
    ["ui_hints.fields.mass.unit", "", "ui_hints.fields.mass.unit"],
    ["ui_hints.fields.mass.order", -1, "ui_hints.fields.mass.order"],
    ["ui_hints.fields.mass.order", 2, "ui_hints.fields.speed.order"],
    ["ui_hints.fields.mass.group", "nope", "ui_hints.fields.mass.group"],
    ["ui_hints.fields.mass.color", "red", "ui_hints.fields.mass.color"],
    ["ui_hints.fields.nope", FIELD, "ui_hints.fields.nope"],
    ["ui_hints.fields.toString", FIELD, "ui_hints.fields.toString"],
    ["results", {}, "results"],
    ["results.0.viewer", "hologram", "results[0].viewer"],
    ["results.0.size", 1, "results[0].size"],
    ["results.1", RESULT, "results[1].kind"],
  ])("rejects %s = %j, naming %s", (path, value, named) => {
    const parse = () => parseToolContract(broken(path, value));
    expect(parse).toThrow(TypeError);
    expect(parse).toThrow(new RegExp(`^${named.replace(/[.[\]]/g, "\\$&")} `));
  });

  it.each([null, [], "text"])("rejects the non-object document %j", (value) => {
    expect(() => parseToolContract(value)).toThrow(/^contract must be/);
  });
});

describe("orderedFields", () => {
  it("follows groups, then order, then ungrouped, then unhinted names", () => {
    const fields = orderedFields(parseToolContract(contract()));
    expect(fields.map(({ name }) => name)).toEqual([
      "speed",
      "mass",
      "shaft",
      "loose",
      "alpha",
      "zeta",
    ]);
    expect(fields[0]).toMatchObject({
      schema: { type: "number", title: "Speed" },
      hint: { control: "number", unit: "m/s", group: "setup" },
      required: true,
    });
    expect(fields[1].required).toBe(false);
    expect(fields[4].hint).toBeUndefined();
  });
});

describe("fetchToolContract", () => {
  afterEach(() => vi.unstubAllGlobals());

  function stubFetch(body: unknown, status = 200) {
    const response = new Response(JSON.stringify(body), { status });
    const mock = vi.fn().mockResolvedValue(response);
    vi.stubGlobal("fetch", mock);
    return mock;
  }

  it("requests the encoded id and returns the parsed contract", async () => {
    const mock = stubFetch({ ...contract(), tool_id: "a/b c" });
    const result = await fetchToolContract("a/b c");
    expect(result.title).toBe("Demo Tool");
    expect(mock.mock.calls[0][0]).toBe("/api/v1/tool-contracts/a%2Fb%20c");
  });

  it("passes the caller's abort signal on", async () => {
    const mock = stubFetch(contract());
    const controller = new AbortController();
    await fetchToolContract("demo", controller.signal);
    controller.abort();
    expect(mock.mock.calls[0][1].signal.aborted).toBe(true);
  });

  it("reports a 404 as an unknown tool", async () => {
    stubFetch({ detail: "no contract" }, 404);
    await expect(fetchToolContract("nope")).rejects.toThrow(UnknownToolError);
  });

  it("keeps other HTTP failures distinct from an unknown tool", async () => {
    stubFetch({ detail: "boom" }, 500);
    await expect(fetchToolContract("demo")).rejects.toThrow(ApiHttpError);
  });

  it("rejects a malformed body and a contract for another tool", async () => {
    stubFetch(broken("schema_version", 9));
    await expect(fetchToolContract("demo")).rejects.toThrow(/schema_version/);
    stubFetch(contract());
    await expect(fetchToolContract("other")).rejects.toThrow(/^tool_id /);
  });
});
