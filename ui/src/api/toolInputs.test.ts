import { describe, expect, it } from "vitest";
import { parseToolContract } from "./toolContract";
import { collectInputs } from "./toolInputs";
import { exampleContract } from "@/test/toolContractExample";

describe("collectInputs (#17336)", () => {
  const LIST = { type: "array", items: { enum: ["a", "b", "c"] } };
  const options = (...chosen: string[]) =>
    ["", "a", "b", "c"].map((o) => `<option ${chosen.includes(o) ? "selected" : ""}>${o}</option>`).join("");
  const vector = (...values: string[]) =>
    values.map((value, axis) => `<input type="number" name="x.${axis}" value="${value}">`).join("");

  it.each<[string, object, string | null, string, unknown]>([
    ["number", { type: "number" }, null, '<input type="number" name="x" value="2.5">', 2.5],
    ["zero", { type: "integer" }, null, '<input type="number" name="x" value="0">', 0],
    ["empty number", { type: "number" }, null, '<input type="number" name="x">', undefined],
    ["checked toggle", { type: "boolean" }, null, '<input type="checkbox" name="x" checked>', true],
    ["unchecked toggle", { type: "boolean" }, null, '<input type="checkbox" name="x">', false],
    ["vector", { type: "array" }, "vector3", vector("1", "0", "-2"), [1, 0, -2]],
    ["empty vector", { type: "array" }, "vector3", vector("", "", ""), undefined],
    ["partial vector", { type: "array" }, "vector3", vector("1", "", "3"), [1, null, 3]],
    ["text", { type: "string" }, null, '<input name="x" value="hi">', "hi"],
    ["empty text", { type: "string" }, null, '<input name="x">', undefined],
    ["empty file", { type: "string" }, "file", '<input type="file" name="x">', undefined],
    ["single select", { enum: ["a", "b"] }, null, `<select name="x">${options("b")}</select>`, "b"],
    ["empty select", { enum: ["a", "b"] }, null, `<select name="x">${options("")}</select>`, undefined],
    ["numeric select", { enum: [1, 2] }, null, '<select name="x"><option selected>2</option></select>', 2],
    ["multi-select", LIST, "select", `<select multiple name="x">${options("a", "c")}</select>`, ["a", "c"]],
    ["empty multi-select", LIST, "select", `<select multiple name="x">${options()}</select>`, []],
  ])("reads a %s", (_name, schema, control, html, expected) => {
    const contract = parseToolContract({
      ...exampleContract(),
      input_schema: { type: "object", properties: { x: schema } },
      ui_hints: { fields: control ? { x: { control, order: 0 } } : {} },
    });
    const form = document.createElement("form");
    form.innerHTML = html;
    expect(collectInputs(contract, form)).toStrictEqual(expected === undefined ? {} : { x: expected });
  });
});
