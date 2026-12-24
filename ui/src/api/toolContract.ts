/**
 * Strict client of the served tool contracts (#17283).
 *
 * Mirrors `src/shared/python/tool_contract/contract.py`: an unknown version,
 * control, viewer or key is a TypeError naming its path, never a guess.
 */

import { ApiHttpError, apiFetchParsed } from "./fetch";
import type {
  FieldHint,
  GroupHint,
  ResultHint,
  ToolContract,
  UiHints,
} from "./generated/types";

export type { ToolContract };
export type ControlKind = FieldHint["control"];
export type ViewerKind = ResultHint["viewer"];
export type JsonObject = Record<string, unknown>;

/** One input in render order; `hint` is absent for an input without hints. */
export interface ToolField {
  name: string;
  schema: JsonObject;
  hint?: FieldHint;
  required: boolean;
}

/** The server has no contract for this tool, as opposed to a failed request. */
export class UnknownToolError extends Error {
  constructor(readonly toolId: string) {
    super(`No tool contract for "${toolId}"`);
    this.name = "UnknownToolError";
  }
}

// Records, so that the compiler rejects a kind missing here or in the schema.
const CONTROLS: Record<ControlKind, true> = {
  number: true,
  slider: true,
  select: true,
  toggle: true,
  text: true,
  file: true,
  vector3: true,
};
const VIEWERS: Record<ViewerKind, true> = {
  dispersion_chart: true,
  kinematics_3d: true,
  report_preview: true,
  download: true,
};

function fail(path: string, problem: string): never {
  throw new TypeError(`${path} ${problem}`);
}

function object(value: unknown, path: string): JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as JsonObject)
    : fail(path || "contract", "must be an object");
}

/** An object whose keys are all in `known`; the root has an empty path. */
function strictObject(value: unknown, path: string, known: string[]) {
  const raw = object(value, path);
  const extra = Object.keys(raw).find((key) => !known.includes(key));
  if (extra !== undefined) {
    fail(path ? `${path}.${extra}` : extra, "is not a known field");
  }
  return raw;
}

function list(value: unknown, path: string): unknown[] {
  return Array.isArray(value) ? value : fail(path, "must be an array");
}

function text(value: unknown, path: string): string {
  return typeof value === "string" && value.trim() !== ""
    ? value
    : fail(path, "must be a non-blank string");
}

function optionalText(value: unknown, path: string): string | null {
  return value == null ? null : text(value, path);
}

function kindOf<K extends string>(
  value: unknown,
  path: string,
  kinds: Record<K, true>,
): K {
  const known = Object.keys(kinds);
  return known.includes(value as string)
    ? (value as K)
    : fail(path, `must be one of ${known.join(", ")}`);
}

/** Fail at the first item whose `key` repeats an earlier one. */
function requireUnique<K extends string>(
  items: Record<K, string>[],
  key: K,
  path: string,
) {
  const values = items.map((item) => item[key]);
  const repeat = values.findIndex((value, i) => values.indexOf(value) !== i);
  if (repeat >= 0) fail(`${path}[${repeat}].${key}`, "is a duplicate");
}

function parseGroup(value: unknown, path: string): GroupHint {
  const raw = strictObject(value, path, ["id", "title"]);
  return {
    id: text(raw.id, `${path}.id`),
    title: text(raw.title, `${path}.title`),
  };
}

function parseField(value: unknown, path: string): FieldHint {
  const known = ["control", "unit", "group", "order", "help"];
  const raw = strictObject(value, path, known);
  const order = raw.order as number;
  if (!Number.isSafeInteger(order) || order < 0) {
    fail(`${path}.order`, "must be a non-negative integer");
  }
  return {
    control: kindOf(raw.control, `${path}.control`, CONTROLS),
    unit: optionalText(raw.unit, `${path}.unit`),
    group: optionalText(raw.group, `${path}.group`),
    order,
    help: optionalText(raw.help, `${path}.help`),
  };
}

function parseResult(value: unknown, path: string): ResultHint {
  const known = ["kind", "media_type", "viewer", "title"];
  const raw = strictObject(value, path, known);
  return {
    kind: text(raw.kind, `${path}.kind`),
    media_type: text(raw.media_type, `${path}.media_type`),
    viewer: kindOf(raw.viewer, `${path}.viewer`, VIEWERS),
    title: text(raw.title, `${path}.title`),
  };
}

function parseInputSchema(value: unknown): ToolContract["input_schema"] {
  const path = "input_schema";
  const raw = object(value, path);
  if (raw.type !== "object") fail(`${path}.type`, 'must be "object"');
  const properties = object(raw.properties, `${path}.properties`);
  for (const [name, property] of Object.entries(properties)) {
    object(property, `${path}.properties.${name}`);
  }
  if (raw.required !== undefined) {
    const names = Object.keys(properties);
    list(raw.required, `${path}.required`).forEach((name, index) => {
      if (!names.includes(name as string)) {
        fail(`${path}.required[${index}]`, "is not in properties");
      }
    });
  }
  return { ...raw, type: "object", properties };
}

function parseHints(value: unknown, inputs: string[]): Required<UiHints> {
  // The schema defaults both to empty; null is not a default.
  const { groups: rawGroups = [], fields: rawFields = {} } = strictObject(
    value,
    "ui_hints",
    ["groups", "fields"],
  );
  const groups = list(rawGroups, "ui_hints.groups").map((group, index) =>
    parseGroup(group, `ui_hints.groups[${index}]`),
  );
  requireUnique(groups, "id", "ui_hints.groups");

  const taken = new Set<string>();
  const entries = Object.entries(object(rawFields, "ui_hints.fields"));
  const fields = entries.map(([name, raw]): [string, FieldHint] => {
    const path = `ui_hints.fields.${name}`;
    if (!inputs.includes(name)) fail(path, "is not in properties");
    const hint = parseField(raw, path);
    if (hint.group !== null && !groups.some(({ id }) => id === hint.group)) {
      fail(`${path}.group`, "is not in ui_hints.groups");
    }
    const place = JSON.stringify([hint.group, hint.order]);
    if (taken.has(place)) fail(`${path}.order`, "is taken in its group");
    taken.add(place);
    return [name, hint];
  });
  return { groups, fields: Object.fromEntries(fields) };
}

/** Validate an untrusted document; throws a TypeError naming the bad path. */
export function parseToolContract(value: unknown): ToolContract {
  const raw = strictObject(value, "", [
    "schema_version",
    "tool_id",
    "title",
    "input_schema",
    "ui_hints",
    "results",
  ]);
  if (raw.schema_version !== 1) fail("schema_version", "must be 1");
  const inputSchema = parseInputSchema(raw.input_schema);
  const results = list(raw.results, "results").map((result, index) =>
    parseResult(result, `results[${index}]`),
  );
  requireUnique(results, "kind", "results");
  return {
    schema_version: 1,
    tool_id: text(raw.tool_id, "tool_id"),
    title: text(raw.title, "title"),
    input_schema: inputSchema,
    ui_hints: parseHints(raw.ui_hints, Object.keys(inputSchema.properties)),
    results,
  };
}

/**
 * Every input in render order, like the Python `ordered_fields`: by group,
 * then `order`; ungrouped after all groups; inputs without a hint last, by
 * name, so that none is ever hidden.
 */
export function orderedFields(contract: ToolContract): ToolField[] {
  const { groups, fields = {} } = contract.ui_hints;
  const { properties, required } = contract.input_schema;
  const requiredNames = (required ?? []) as string[];
  const rank = (hint: FieldHint) => {
    const index = groups.findIndex(({ id }) => id === hint.group);
    return index < 0 ? groups.length : index;
  };
  const hinted = Object.keys(fields).sort(
    (a, b) =>
      rank(fields[a]) - rank(fields[b]) || fields[a].order - fields[b].order,
  );
  const unhinted = Object.keys(properties)
    .filter((name) => !hinted.includes(name))
    .sort();
  return [...hinted, ...unhinted].map((name) => ({
    name,
    schema: properties[name] as JsonObject,
    hint: hinted.includes(name) ? fields[name] : undefined,
    required: requiredNames.includes(name),
  }));
}

/**
 * Fetch and validate one contract. Rejects with `UnknownToolError` on a 404,
 * `TypeError` on a malformed contract, and as `apiFetch` does otherwise.
 */
export async function fetchToolContract(
  toolId: string,
  signal?: AbortSignal,
): Promise<ToolContract> {
  const path = `/api/v1/tool-contracts/${encodeURIComponent(toolId)}`;
  try {
    const contract = await apiFetchParsed(path, parseToolContract, { signal });
    if (contract.tool_id !== toolId) fail("tool_id", `is not "${toolId}"`);
    return contract;
  } catch (error) {
    if (error instanceof ApiHttpError && error.status === 404) {
      throw new UnknownToolError(toolId);
    }
    throw error;
  }
}
