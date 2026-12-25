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

/** One input list, exactly as the served contract carries it. */
export interface ServedArraySelect {
  name: string;
  group: string;
  property: {
    type: "array";
    title: string;
    items: { type: string; enum: string[] };
    default?: string[];
    description?: string;
    minItems?: number;
  };
  hint: {
    control: "select";
    group: string;
    order: number;
    unit: null;
    help?: string;
  };
}

/**
 * The `array` inputs a served contract offers with a `select` hint, copied from
 * the code that builds them so a change to either shape fails here: `checked`
 * of `src/tools/swing_report_package/tool_contract.py` and `engines` of the
 * `perturbation_analysis` contract derived from
 * `src/api/routes/cross_engine.py` (#17330). Their choices live in `items.enum`,
 * which a single-choice `<select>` cannot express (#17336).
 */
export const SERVED_ARRAY_SELECTS = {
  checked: {
    name: "checked",
    group: "contents",
    property: {
      items: {
        type: "string",
        enum: [
          "case_ztcf", "case_zvcf", "case_total", "tip_to_tail",
          "midhands_ztcf", "midhands_zvcf", "midhands_total", "case_grid",
          "midhands_grid", "phase_sheet", "midhands_phase_sheet",
          "report_charts", "swing_summary",
        ],
      },
      title: "Items",
      type: "array",
    },
    hint: {
      control: "select",
      unit: null,
      group: "contents",
      order: 3,
      help:
        "Items to produce. Charts and the summary stay unavailable: "
        + "they need a results file that only the command line takes.",
    },
  },
  engines: {
    name: "engines",
    group: "engines",
    property: {
      items: { type: "string", enum: ["mujoco", "drake", "pinocchio", "pendulum_stub"] },
      type: "array",
      title: "Engines",
      description: "Engine names to compare; each must be a recognised engine.",
      default: ["pendulum_stub"],
      minItems: 1,
    },
    hint: { control: "select", unit: null, group: "engines", order: 0 },
  },
} as const satisfies Record<string, ServedArraySelect>;

/** A contract whose only input is one served `array` + `select` input. */
export function arraySelectContract(key: keyof typeof SERVED_ARRAY_SELECTS): unknown {
  const { name, group, property, hint } = SERVED_ARRAY_SELECTS[key];
  return {
    schema_version: 1,
    tool_id: `${key}_tool`,
    title: `${group} tool`,
    input_schema: { type: "object", properties: { [name]: property }, required: [name] },
    ui_hints: {
      groups: [{ id: group, title: group[0].toUpperCase() + group.slice(1) }],
      fields: { [name]: hint },
    },
    results: [
      { kind: "manifest", media_type: "application/json", title: "Manifest", viewer: "download" },
    ],
  };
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
