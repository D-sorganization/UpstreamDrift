/** A `tool-contract` v1 document using every control; keys are not in render order. */
const EXAMPLE = {
  schema_version: 1,
  tool_id: "example_tool",
  title: "Example Tool",
  input_schema: {
    type: "object",
    $defs: { Club: { enum: ["driver", "7-iron"], type: "string" } },
    properties: {
      notes: { type: "string" },
      club: { anyOf: [{ $ref: "#/$defs/Club" }, { type: "null" }], default: null },
      label: { type: "string", title: "Label" },
      shot_file: { type: "string", title: "Shot File" },
      mirror: { type: "boolean", title: "Mirror", default: true },
      wind: { type: "array", title: "Wind", default: [1, 0, -2] },
      seed: { type: "integer", title: "Seed", default: 7 },
      path_sd: { type: "number", title: "Path Spread", minimum: 0 },
      face_sd: { type: "number", title: "Face Spread", minimum: 0, maximum: 10, default: 2.5 },
      shots: { type: "integer", title: "Shots", minimum: 1 },
      shape: { enum: ["straight", "draw", "fade"], title: "Shape" },
    },
    required: ["shots", "shape", "wind"],
  },
  ui_hints: {
    groups: [
      { id: "pattern", title: "Pattern" },
      { id: "advanced", title: "Advanced" },
    ],
    fields: {
      label: { control: "text", order: 0 },
      shot_file: { control: "file", group: "advanced", order: 3 },
      mirror: { control: "toggle", group: "advanced", order: 2 },
      wind: { control: "vector3", unit: "m/s", group: "advanced", order: 1 },
      seed: { control: "number", group: "advanced", order: 0, unit: null, help: null },
      path_sd: { control: "slider", unit: "deg", group: "pattern", order: 6 },
      face_sd: { control: "slider", unit: "deg", group: "pattern", order: 5, help: "Face angle spread at impact." },
      shots: { control: "number", group: "pattern", order: 1 },
      shape: { control: "select", group: "pattern", order: 0 },
    },
  },
  results: [
    { kind: "dispersion", media_type: "application/json", title: "Dispersion", viewer: "dispersion_chart" },
    { kind: "csv", media_type: "text/csv", title: "Shot Table", viewer: "download" },
  ],
};

export function exampleContract(): typeof EXAMPLE {
  return structuredClone(EXAMPLE);
}

/** The example with the value at `path` replaced. */
export function withValue(path: (string | number)[], value: unknown): unknown {
  const root = exampleContract();
  let target = root as unknown as Record<string | number, unknown>;
  for (const key of path.slice(0, -1)) {
    target = target[key] as Record<string | number, unknown>;
  }
  target[path[path.length - 1]] = value;
  return root;
}

/** The example with the two list inputs the server really serves, with their hints. */
export function listContract() {
  const checked = [
    "case_ztcf", "case_zvcf", "case_total", "tip_to_tail", "midhands_ztcf", "midhands_zvcf", "midhands_total",
    "case_grid", "midhands_grid", "phase_sheet", "midhands_phase_sheet", "report_charts", "swing_summary",
  ];
  return {
    ...exampleContract(),
    input_schema: {
      type: "object",
      properties: {
        engines: { // perturbation_analysis
          description: "Engine names to compare; each must be a recognised engine.",
          items: { type: "string", enum: ["mujoco", "drake", "pinocchio", "pendulum_stub"] },
          minItems: 1, title: "Engines", type: "array", default: ["pendulum_stub"],
        },
        checked: { items: { type: "string", enum: checked }, title: "Items", type: "array" }, // swing_report_package
        package: { title: "Package", type: "string", enum: ["default", "midhands", "full"], default: "default" },
      },
      required: ["package", "checked"],
    },
    ui_hints: {
      groups: [{ id: "contents", title: "Contents" }],
      fields: {
        engines: { control: "select", unit: null, group: "contents", order: 0 },
        package: { control: "select", unit: null, group: "contents", order: 2, help: "Named starting set of catalog items." },
        checked: { control: "select", unit: null, group: "contents", order: 3, help: "Items to produce." },
      },
    },
  };
}

/** A pending run of the example tool as the server reports it; `undefined` drops a key. */
export const exampleRun = (change: Record<string, unknown> = {}): Record<string, unknown> =>
  JSON.parse(JSON.stringify({
    run_id: "run-1", tool_id: "example_tool", status: "pending", progress_percent: 0,
    input_digest: "d1", error: null, results: null, ...change,
  }));
