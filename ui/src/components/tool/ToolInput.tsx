/**
 * One input of a tool, drawn from its contract alone (#17283): label, unit,
 * required marker, help text, default and the control its hint names.
 */

import { useId, useState, type JSX } from "react";
import type { ControlKind, JsonObject, ToolField } from "@/api/toolContract";
import { Input, Select } from "@/components/ui";

const finite = (value: unknown) =>
  Number.isFinite(value) ? (value as number) : undefined;
const textOf = (value: unknown) => (value == null ? "" : String(value));
const array = (value: unknown) =>
  Array.isArray(value) ? (value as unknown[]) : [];

/** The choices of an enum property, or of an array of enum items. */
function choices({ type, items, enum: values }: JsonObject): string[] {
  const source = type === "array" ? (items as JsonObject)?.enum : values;
  return array(source).map(String);
}

/** The native constraints that a number's schema states. */
function numberLimits(schema: JsonObject) {
  return {
    min: finite(schema.minimum),
    max: finite(schema.maximum),
    step: finite(schema.multipleOf) ?? (schema.type === "integer" ? 1 : "any"),
  };
}

interface ControlProps {
  schema: JsonObject;
  /** Attributes that tie the control to its label, note and help text. */
  aria: { id: string; "aria-describedby"?: string; "aria-required"?: true };
  labelId: string;
}

/** The control kinds that are plain HTML inputs share their type names. */
function inputControl(type: "number" | "text" | "file") {
  return function InputControl({ schema, aria }: ControlProps) {
    return (
      <Input
        {...aria}
        {...(type === "number" ? numberLimits(schema) : {})}
        type={type}
        className="min-h-11 w-full file:mr-3 file:h-6.5 file:rounded file:bg-surface file:px-2"
        defaultValue={type === "file" ? undefined : textOf(schema.default)}
      />
    );
  };
}

function SliderControl({ schema, aria }: ControlProps) {
  const limits = numberLimits(schema);
  const [value, setValue] = useState(finite(schema.default) ?? limits.min);
  return (
    <div className="flex items-center gap-3">
      <input
        id={aria.id}
        aria-describedby={aria["aria-describedby"]}
        {...limits}
        type="range"
        className="sidekick-focus-ring min-h-11 min-w-0 flex-1"
        style={{ accentColor: "var(--sidekick-color-accent)" }}
        value={value}
        onChange={(event) => setValue(event.target.valueAsNumber)}
      />
      <span aria-hidden="true" className="min-w-12 text-right tabular-nums">
        {Number(value?.toPrecision(6))}
      </span>
    </div>
  );
}

function SelectControl({ schema, aria }: ControlProps) {
  const options = choices(schema);
  const initial = textOf(schema.default);
  const chosen = options.includes(initial);
  return (
    <Select
      {...aria}
      className="min-h-11 w-full"
      defaultValue={chosen ? initial : ""}
    >
      {!chosen && (
        <option value="">
          {options.length ? "Choose an Option" : "No Options in Contract"}
        </option>
      )}
      {options.map((option) => (
        <option key={option}>{option}</option>
      ))}
    </Select>
  );
}

function MultiSelectControl({ schema, aria, labelId }: ControlProps) {
  const initial = array(schema.default).map(String);
  return (
    <div
      id={aria.id}
      role="group"
      aria-labelledby={labelId}
      aria-describedby={aria["aria-describedby"]}
      className="grid grid-cols-1 gap-x-4 sm:grid-cols-2"
    >
      {choices(schema).map((option) => (
        <label key={option} className="flex min-h-11 items-center gap-2">
          <input
            type="checkbox"
            className="sidekick-focus-ring size-5 shrink-0"
            defaultChecked={initial.includes(option)}
          />
          {option}
        </label>
      ))}
    </div>
  );
}

function ToggleControl({ schema, aria }: ControlProps) {
  return (
    <input
      {...aria}
      type="checkbox"
      role="switch"
      className="sidekick-focus-ring size-5 shrink-0"
      defaultChecked={schema.default === true}
    />
  );
}

function Vector3Control({ schema, aria, labelId }: ControlProps) {
  const initial = array(schema.default);
  return (
    <div
      id={aria.id}
      role="group"
      aria-labelledby={labelId}
      aria-describedby={aria["aria-describedby"]}
      className="grid grid-cols-3 gap-2"
    >
      {["X", "Y", "Z"].map((axis, index) => (
        <label key={axis} className="flex min-w-0 items-center gap-2">
          {axis}
          <Input
            {...numberLimits((schema.items ?? {}) as JsonObject)}
            type="number"
            aria-required={aria["aria-required"]}
            className="min-h-11 w-full min-w-0"
            defaultValue={finite(initial[index])}
          />
        </label>
      ))}
    </div>
  );
}

const CONTROLS: Record<ControlKind, (props: ControlProps) => JSX.Element> = {
  number: inputControl("number"),
  slider: SliderControl,
  select: SelectControl,
  toggle: ToggleControl,
  text: inputControl("text"),
  file: inputControl("file"),
  vector3: Vector3Control,
};

/** The hinted control, or for an input without a hint the one its type needs. */
function controlKind({ schema, hint }: ToolField): ControlKind {
  if (hint?.control === "slider") {
    // A slider needs both ends; inventing them would misstate the tool.
    const { min, max } = numberLimits(schema);
    return min === undefined || max === undefined ? "number" : "slider";
  }
  if (hint) return hint.control;
  if (choices(schema).length > 0) return "select";
  if (schema.type === "boolean") return "toggle";
  const numeric = schema.type === "number" || schema.type === "integer";
  return numeric ? "number" : "text";
}

/** One labelled input of a tool; the control keeps its own value. */
export function ToolInput({ field }: { field: ToolField }) {
  const { name, schema, hint, required } = field;
  const id = useId();
  const kind = controlKind(field);
  const multiple = kind === "select" && schema.type === "array";
  const Control = multiple ? MultiSelectControl : CONTROLS[kind];
  const Label = multiple || kind === "vector3" ? "span" : "label";
  const title = typeof schema.title === "string" ? schema.title : name;
  const note = [hint?.unit, required && "Required"].filter(Boolean).join(" · ");
  const describedBy = [note && `${id}-note`, hint?.help && `${id}-help`];
  const control = (
    <Control
      schema={schema}
      labelId={`${id}-label`}
      aria={{
        id,
        "aria-describedby": describedBy.filter(Boolean).join(" ") || undefined,
        "aria-required": required || undefined,
      }}
    />
  );
  return (
    <div data-field={name} className={multiple ? "md:col-span-2" : undefined}>
      <div className="flex flex-wrap items-center gap-x-3 pb-1">
        <Label
          id={`${id}-label`}
          htmlFor={Label === "label" ? id : undefined}
          className={`font-semibold ${
            kind === "toggle" ? "flex min-h-11 items-center gap-2" : ""
          }`}
        >
          {kind === "toggle" && control}
          {title}
        </Label>
        {note && (
          <span id={`${id}-note`} className="text-token-muted">
            {note}
          </span>
        )}
      </div>
      {kind !== "toggle" && control}
      {hint?.help && (
        <p id={`${id}-help`} className="pt-1 text-token-muted">
          {hint.help}
        </p>
      )}
    </div>
  );
}
