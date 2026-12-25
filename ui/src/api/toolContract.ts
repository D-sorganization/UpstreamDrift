/**
 * Client for the `tool-contract` v1 document (#17283, epic #17252).
 *
 * Mirrors the strict models in `src/shared/python/tool_contract/`: a version,
 * control, viewer or key this client does not know is rejected, never guessed.
 */

import { apiFetchParsed } from "./fetch";
import { fail, isRecord } from "./schemas";

const CONTROLS = ["number", "slider", "select", "toggle", "text", "file", "vector3"] as const;
const VIEWERS = ["dispersion_chart", "kinematics_3d", "report_preview", "download"] as const;

export type ControlKind = (typeof CONTROLS)[number];
export type ViewerKind = (typeof VIEWERS)[number];
type JsonObject = Record<string, unknown>;

export interface GroupHint {
  id: string;
  title: string;
}

export interface FieldHint {
  control: ControlKind;
  order: number;
  unit?: string | null;
  group?: string | null;
  help?: string | null;
}

export interface ResultHint {
  kind: string;
  media_type: string;
  viewer: ViewerKind;
  title: string;
}

export interface ToolContract {
  schema_version: 1;
  tool_id: string;
  title: string;
  input_schema: JsonObject & { type: "object"; properties: JsonObject; required?: string[] };
  ui_hints: { groups?: GroupHint[]; fields?: Record<string, FieldHint> };
  results: ResultHint[];
}

/** One input, resolved from its schema and hint, ready to render. */
export interface ToolField {
  name: string;
  label: string;
  control: ControlKind;
  required: boolean;
  unit?: string;
  help?: string;
  options: unknown[];
  /** A `select` whose schema type is `array`: several choices at once. */
  multiple: boolean;
  integer: boolean;
  minimum?: number;
  maximum?: number;
  defaultValue?: unknown;
}

export interface ToolSection {
  title: string;
  fields: ToolField[];
}

/** Own keys only, so an input named "constructor" is not found by accident. */
const hasKey = (object: object, key: string): boolean => Object.keys(object).includes(key);

function record(value: unknown, path: string, keys?: readonly string[]): JsonObject {
  if (!isRecord(value)) fail(`${path} must be an object`);
  const unknown = keys && Object.keys(value).find((key) => !keys.includes(key));
  if (unknown !== undefined) fail(`${path} has unknown key "${unknown}"`);
  return value;
}

function list(value: unknown, path: string): unknown[] {
  if (!Array.isArray(value)) fail(`${path} must be an array`);
  return value;
}

function text(value: unknown, path: string): void {
  if (typeof value !== "string" || !value.trim()) fail(`${path} must be a non-blank string`);
}

function optionalText(value: unknown, path: string): void {
  if (value !== undefined && value !== null) text(value, path);
}

function oneOf(value: unknown, allowed: readonly unknown[], path: string): void {
  if (!allowed.includes(value)) fail(`${path} must be one of ${allowed.join("|")}`);
}

function unique(values: unknown[], what: string): void {
  const repeated = values.find((value, index) => values.indexOf(value) !== index);
  if (repeated !== undefined) fail(`duplicate ${what} "${String(repeated)}"`);
}

function checkHints(value: unknown, properties: JsonObject): void {
  const hints = record(value, "ui_hints", ["groups", "fields"]);
  const groupIds = list(hints.groups ?? [], "ui_hints.groups").map((item, i) => {
    const path = `ui_hints.groups[${i}]`;
    const group = record(item, path, ["id", "title"]);
    text(group.id, `${path}.id`);
    text(group.title, `${path}.title`);
    return group.id;
  });
  unique(groupIds, "group id");
  const slots = Object.entries(record(hints.fields ?? {}, "ui_hints.fields")).map(([name, item]) => {
    const path = `ui_hints.fields.${name}`;
    const hint = record(item, path, ["control", "order", "unit", "group", "help"]);
    if (!hasKey(properties, name)) fail(`${path} names an input that does not exist`);
    oneOf(hint.control, CONTROLS, `${path}.control`);
    if (!Number.isInteger(hint.order) || (hint.order as number) < 0) {
      fail(`${path}.order must be a non-negative integer`);
    }
    for (const key of ["unit", "group", "help"]) optionalText(hint[key], `${path}.${key}`);
    const group = hint.group ?? null;
    if (group !== null && !groupIds.includes(group)) fail(`${path} names unknown group "${String(group)}"`);
    return `${String(group)}, order ${String(hint.order)}`;
  });
  unique(slots, "field position in group");
}

/**
 * Validate a served contract.
 *
 * @returns The same document, typed.
 * @throws ResponseValidationError naming the offending member.
 */
export function parseToolContract(raw: unknown): ToolContract {
  const doc = record(raw, "tool contract", [
    "schema_version", "tool_id", "title", "input_schema", "ui_hints", "results",
  ]);
  oneOf(doc.schema_version, [1], "schema_version");
  text(doc.tool_id, "tool_id");
  text(doc.title, "title");
  const schema = record(doc.input_schema, "input_schema");
  oneOf(schema.type, ["object"], "input_schema.type");
  const properties = record(schema.properties, "input_schema.properties");
  for (const name of list(schema.required ?? [], "input_schema.required")) {
    if (typeof name !== "string" || !hasKey(properties, name)) {
      fail(`input_schema.required names "${String(name)}", which is not an input`);
    }
  }
  checkHints(doc.ui_hints, properties);
  const kinds = list(doc.results, "results").map((item, i) => {
    const path = `results[${i}]`;
    const result = record(item, path, ["kind", "media_type", "viewer", "title"]);
    for (const key of ["kind", "media_type", "title"]) text(result[key], `${path}.${key}`);
    oneOf(result.viewer, VIEWERS, `${path}.viewer`);
    return result.kind;
  });
  unique(kinds, "result kind");
  const contract = doc as unknown as ToolContract;
  toolSections(contract); // Every input must also resolve to a control.
  return contract;
}

/** Follow local `$ref`s and the non-null branch of an optional (`anyOf`) input. */
function resolveInput(root: JsonObject, value: unknown, path: string, depth = 0): JsonObject {
  const schema = record(value, path);
  if (depth > 8) fail(`${path} has too many nested references`);
  let target: unknown;
  if (typeof schema.$ref === "string") {
    const name = /^#\/\$defs\/([^/]+)$/.exec(schema.$ref)?.[1];
    target = name && record(root.$defs, "input_schema.$defs")[name];
  } else if (Array.isArray(schema.anyOf)) {
    const branches = schema.anyOf.filter((item) => !isRecord(item) || item.type !== "null");
    if (branches.length !== 1) return schema;
    target = branches[0];
  } else {
    return schema;
  }
  return { ...resolveInput(root, target, path, depth + 1), ...schema };
}

/** The choices a schema publishes, from `enum` or a single `const`. */
function optionValues(schema: JsonObject): unknown[] {
  if ("const" in schema) return [schema.const];
  return Array.isArray(schema.enum) ? schema.enum : [];
}

function defaultControl(schema: JsonObject, options: unknown[]): ControlKind {
  if (options.length > 0) return "select";
  if (schema.type === "boolean") return "toggle";
  return schema.type === "number" || schema.type === "integer" ? "number" : "text";
}

function toField(contract: ToolContract, name: string, hint?: FieldHint): ToolField {
  const root = contract.input_schema;
  const path = `input_schema.properties.${name}`;
  const schema = resolveInput(root, root.properties[name], path);
  // A list input carries its choices on the element schema (`items.enum`).
  const items = schema.type === "array" && schema.items !== undefined
    ? resolveInput(root, schema.items, `${path}.items`)
    : undefined;
  const options = optionValues(items ?? schema);
  const control = hint?.control ?? defaultControl(schema, options);
  if (control === "select" && options.length === 0) fail(`input "${name}" is a select without options`);
  const bound = (value: unknown) => (typeof value === "number" ? value : undefined);
  return {
    name,
    label: typeof schema.title === "string" ? schema.title : name,
    control,
    required: root.required?.includes(name) ?? false,
    unit: hint?.unit ?? undefined,
    help: hint?.help ?? (typeof schema.description === "string" ? schema.description : undefined),
    options,
    multiple: control === "select" && schema.type === "array",
    integer: schema.type === "integer",
    minimum: bound(schema.minimum),
    maximum: bound(schema.maximum),
    defaultValue: schema.default ?? undefined,
  };
}

/**
 * Every input in render order, matching Python's `ordered_fields`: groups in
 * page order, then ungrouped inputs, then inputs without a hint by name.
 */
export function toolSections(contract: ToolContract): ToolSection[] {
  const { groups = [], fields = {} } = contract.ui_hints;
  const inGroup = (id: string | null) =>
    Object.entries(fields)
      .filter(([, hint]) => (hint.group ?? null) === id)
      .sort(([, a], [, b]) => a.order - b.order)
      .map(([name, hint]) => toField(contract, name, hint));
  const unhinted = Object.keys(contract.input_schema.properties)
    .filter((name) => !hasKey(fields, name))
    .sort()
    .map((name) => toField(contract, name));
  return [
    ...groups.map(({ id, title }) => ({ title, fields: inGroup(id) })),
    { title: groups.length > 0 ? "Other Inputs" : "Inputs", fields: [...inGroup(null), ...unhinted] },
  ].filter((section) => section.fields.length > 0);
}

/** Fetch and validate the contract of one tool. */
export async function fetchToolContract(toolId: string, signal?: AbortSignal): Promise<ToolContract> {
  const path = `/api/v1/tool-contracts/${encodeURIComponent(toolId)}`;
  const contract = await apiFetchParsed(path, parseToolContract, { signal });
  if (contract.tool_id !== toolId) fail(`expected tool "${toolId}" but received "${contract.tool_id}"`);
  return contract;
}
