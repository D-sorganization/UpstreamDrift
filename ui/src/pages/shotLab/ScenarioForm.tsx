import { useState } from "react";
import { Play } from "lucide-react";
import type { LabControls, LabField, LabRequest } from "@/api/generated/types";

// The catalog supplies the editable spread keys, including any added by the server.
export type PreviewRequest = Omit<LabRequest, "spreads"> & Pick<LabControls, "spreads">;
type Preset = LabRequest["preset"];
type Draft = Record<string, string | number>;
type Field = Omit<LabField, "step"> & { step: number | "any" };
interface Props {
  controls: LabControls;
  busy: boolean;
  onEdit: () => void;
  onRun: (request: PreviewRequest) => void;
}

const inputStyle = "focus-ring rounded-md border border-gray-600 bg-gray-950 px-2 py-1.5 text-sm tabular-nums text-white disabled:opacity-60 aria-invalid:border-amber-400";
const isShape = (name: string) => name !== "custom" && name !== "neutral";
const sdKey = (key: string) => "sd_" + key;

function invalid(field: Field, raw: string | number) {
  const value = Number(raw);
  return raw === "" || !Number.isFinite(value)
    || value < field.minimum || value > field.maximum
    || (field.group === "Sampling" && !Number.isInteger(value));
}

function defaults(controls: LabControls): Draft {
  const draft: Draft = { ...controls.presets.custom, seed: controls.seed, count: controls.count };
  for (const [key, sd] of Object.entries(controls.spreads)) draft[sdKey(key)] = sd;
  return draft;
}

/** Keep empty inputs editable. Convert to numbers only for a validated preview. */
export function ScenarioForm({ controls, busy, onEdit, onRun }: Props) {
  const [preset, setPreset] = useState<Preset>("custom");
  const [draft, setDraft] = useState(() => defaults(controls));
  const spreads: Field[] = controls.fields
    .filter(({ key }) => key in controls.spreads)
    .map(({ key, label, group }) => ({
      key: sdKey(key), group, label: label + " SD", minimum: 0, maximum: 100, step: "any",
    }));
  const sampling: Field[] = [
    { key: "seed", label: "Seed", group: "Sampling", minimum: 0, maximum: 2147483647, step: 1 },
    { key: "count", label: "Attempts per group", group: "Sampling", minimum: 1, maximum: controls.max_count, step: 1 },
  ];
  const issue = [...sampling, ...controls.fields, ...spreads].find(
    (field) => invalid(field, draft[field.key]),
  );

  function submit(form: HTMLFormElement) {
    if (issue || busy) return;
    const flags = new FormData(form);
    onRun({
      preset,
      values: Object.fromEntries(
        controls.fields.map(({ key }) => [key, Number(draft[key])]),
      ),
      spreads: Object.fromEntries(
        Object.keys(controls.spreads).map((key) => [key, Number(draft[sdKey(key)])]),
      ),
      seed: Number(draft.seed),
      count: Number(draft.count),
      left: flags.has("left"),
      setup: flags.has("setup"),
      residual: flags.has("residual"),
    });
  }

  function numeric(field: Field, slider = false, disabled = false) {
    const { key, label, minimum, maximum, step } = field;
    const props = {
      min: minimum, max: maximum, step, disabled, value: draft[key],
      onChange: (event: React.ChangeEvent<HTMLInputElement>) =>
        setDraft({ ...draft, [key]: event.target.value }),
    };
    return (
      <div key={key} className="min-w-0">
        <label className="flex items-center justify-between gap-2">
          {label}
          <input
            type="number"
            {...props}
            aria-invalid={invalid(field, draft[key])}
            className={inputStyle + (key === "seed" ? " w-32" : " w-24")}
          />
        </label>
        {slider && (
          <input
            type="range"
            {...props}
            aria-label={label + " slider"}
            className="focus-ring block w-full accent-emerald-400"
          />
        )}
      </div>
    );
  }

  return (
    <form
      aria-label="Shot Lab scenario"
      noValidate
      onChange={onEdit}
      onSubmit={(event) => {
        event.preventDefault();
        submit(event.currentTarget);
      }}
      className="min-w-0 divide-y divide-gray-700 border-r border-gray-700 bg-gray-900 text-sm text-gray-200 accent-emerald-400 lg:overflow-y-auto"
    >
      <div className="flex flex-wrap items-end justify-between gap-2 p-4">
        <label className="grid gap-1">
          Preset
          <select
            value={preset}
            className={inputStyle}
            onChange={(event) => {
              const name = event.target.value as Preset;
              setPreset(name);
              setDraft({ ...draft, ...controls.presets[name] });
            }}
          >
            {Object.keys(controls.presets).map((name) => (
              <option key={name} value={name}>
                {name[0].toUpperCase() + name.slice(1)}{isShape(name) && " (illustrative)"}
              </option>
            ))}
          </select>
        </label>
        <label className="flex min-h-9 items-center gap-2">
          <input name="left" type="checkbox" /> Left-handed
        </label>
      </div>

      <fieldset className="min-w-0 space-y-3 px-4 pb-4">
        <legend className="heading-sub pt-4">Setup</legend>
        {controls.fields.filter((f) => f.group === "Setup").map((field) => numeric(field, true))}
      </fieldset>
      <fieldset className="min-w-0 space-y-2 px-4 pb-4">
        <legend className="heading-sub pt-4">Transfer Fraction (Assumed)</legend>
        {controls.fields
          .filter((field) => field.group === "Transfer Fraction (Assumed)")
          .map((field) => numeric(field, false, !isShape(preset)))}
        <div className="text-xs text-gray-300">
          {Number(draft.alignment_gain) === 0 && <p>Alignment has no effect at zero gain.</p>}
          {Number(draft.grip_gain) === 0 && <p>Grip has no effect at zero gain.</p>}
          {!isShape(preset) && <p>Choose an illustrative preset to edit gains.</p>}
        </div>
      </fieldset>
      <details className="space-y-2 p-4">
        <summary className="heading-sub focus-ring cursor-pointer">Delivery and Arc</summary>
        {controls.fields.filter((f) => f.group === "Delivery and Arc").map((field) => numeric(field))}
      </details>
      <fieldset className="min-w-0 space-y-2 px-4 pb-4">
        <legend className="heading-sub pt-4">Sampling</legend>
        {sampling.map((field) => numeric(field))}
        <div className="flex flex-wrap justify-between gap-2">
          <label className="flex items-center gap-2">
            <input name="setup" type="checkbox" defaultChecked /> Setup variability
          </label>
          <label className="flex items-center gap-2">
            <input name="residual" type="checkbox" defaultChecked /> Residual variability
          </label>
        </div>
      </fieldset>
      <details className="space-y-2 p-4">
        <summary className="heading-sub focus-ring cursor-pointer">Standard Deviations (SD)</summary>
        {spreads.map((field) => numeric(field))}
      </details>
      <div className="sticky bottom-0 space-y-2 bg-gray-900 p-4">
        {issue && (
          <p role="alert" className="text-amber-300">
            {issue.label} requires {issue.group === "Sampling" ? "a whole number" : "a number"} from {issue.minimum} to {issue.maximum}.
          </p>
        )}
        <button
          type="submit"
          disabled={busy || !!issue}
          className="focus-ring flex min-h-11 w-full items-center justify-center gap-2 rounded-md bg-emerald-400 font-semibold text-gray-950 hover:bg-emerald-300 disabled:bg-gray-500"
        >
          <Play aria-hidden="true" size={16} />
          {busy ? "Running…" : "Run Preview"}
        </button>
      </div>
    </form>
  );
}
