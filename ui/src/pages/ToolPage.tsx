/**
 * Generic tool page (#17283, epic #17252): renders any tool from its served
 * contract. Nothing here may depend on which tool it is; `toolId` only selects
 * the contract to fetch.
 */

import { useEffect, useId, useState, type ReactNode } from "react";
import { Link, useParams } from "react-router";
import { ApiHttpError, describeApiError } from "@/api/fetch";
import {
  fetchToolContract,
  toolSections,
  type ToolContract,
  type ToolField,
  type ViewerKind,
} from "@/api/toolContract";
import { WorkspaceShell } from "@/components/layout/WorkspaceShell";
import { Button, Input, Select } from "@/components/ui";
import { NotFoundPage } from "./NotFound";
import { usePageTitle } from "@/utils/usePageTitle";

const VIEWER_LABELS: Record<ViewerKind, string> = {
  dispersion_chart: "Dispersion chart",
  kinematics_3d: "3D kinematics",
  report_preview: "Report preview",
  download: "Download",
};
const PANEL = "min-w-0 rounded-md border border-token-border bg-surface p-4";

function labelText({ label, unit, required }: ToolField): string {
  return `${label}${unit ? ` (${unit})` : ""}${required ? " (required)" : ""}`;
}

interface ControlProps {
  field: ToolField;
  id: string;
  describedBy?: string;
}

function SliderControl({ field, id, describedBy }: ControlProps) {
  const [value, setValue] = useState(Number(field.defaultValue ?? field.minimum));
  return (
    <div className="flex items-center gap-3">
      <input
        type="range"
        id={id}
        name={field.name}
        aria-describedby={describedBy}
        min={field.minimum}
        max={field.maximum}
        step={field.integer ? 1 : "any"}
        value={value}
        onChange={(event) => setValue(event.target.valueAsNumber)}
        className="min-w-0 flex-1 accent-primary"
      />
      <output htmlFor={id} className="w-16 text-right text-sm tabular-nums">
        {Number(value.toFixed(3))}
      </output>
    </div>
  );
}

function FieldControl({ field, id, describedBy }: ControlProps) {
  const { control, name, required, defaultValue } = field;
  const common = { id, name, required, "aria-describedby": describedBy, className: "w-full" };
  const initial = defaultValue === undefined ? undefined : String(defaultValue);
  const bounded = field.minimum !== undefined && field.maximum !== undefined;
  if (control === "slider" && bounded) {
    return <SliderControl field={field} id={id} describedBy={describedBy} />;
  }
  switch (control) {
    case "select": {
      // A list input preselects its whole default list; a single one its value.
      const chosen = Array.isArray(defaultValue) ? defaultValue.map(String) : [];
      return (
        <Select
          {...common}
          multiple={field.multiple}
          defaultValue={field.multiple ? chosen : initial ?? ""}
        >
          {field.multiple ? null : <option value="">Select…</option>}
          {field.options.map((option) => (
            <option key={String(option)} value={String(option)}>
              {String(option)}
            </option>
          ))}
        </Select>
      );
    }
    case "number":
    case "slider": // Without both limits a range input would invent them.
      return (
        <Input
          {...common}
          type="number"
          min={field.minimum}
          max={field.maximum}
          step={field.integer ? 1 : "any"}
          defaultValue={initial}
        />
      );
    case "file":
      return <Input {...common} type="file" />;
    default:
      return <Input {...common} type="text" defaultValue={initial} />;
  }
}

function FieldRow({ field }: { field: ToolField }) {
  const id = useId();
  const helpId = field.help ? `${id}-help` : undefined;
  const label = labelText(field);
  const help = field.help && (
    <p id={helpId} className="mt-1 text-xs text-token-muted">
      {field.help}
    </p>
  );
  if (field.control === "vector3") {
    const start = Array.isArray(field.defaultValue) ? field.defaultValue : [];
    return (
      <fieldset aria-describedby={helpId} className="min-w-0">
        <legend className="mb-1 text-sm">{label}</legend>
        <div className="flex gap-2">
          {["X", "Y", "Z"].map((axis, index) => (
            <label key={axis} className="flex min-w-0 flex-1 items-center gap-1 text-sm">
              {axis}
              <Input
                type="number"
                step="any"
                name={`${field.name}.${index}`}
                required={field.required}
                defaultValue={start[index]}
                className="w-full min-w-0"
              />
            </label>
          ))}
        </div>
        {help}
      </fieldset>
    );
  }
  if (field.control === "toggle") {
    return (
      <div>
        <label className="touch-target inline-flex items-center gap-2 text-sm">
          <input
            type="checkbox"
            name={field.name}
            aria-describedby={helpId}
            defaultChecked={field.defaultValue === true}
            className="h-4 w-4 accent-primary"
          />
          {label}
        </label>
        {help}
      </div>
    );
  }
  return (
    <div>
      <label htmlFor={id} className="mb-1 block text-sm">
        {label}
      </label>
      <FieldControl field={field} id={id} describedBy={helpId} />
      {help}
    </div>
  );
}

function Frame({ children }: { children: ReactNode }) {
  return (
    <WorkspaceShell>
      <div className="flex-1 overflow-y-auto bg-canvas p-4 text-token-text">
        <Link to="/" className="mb-3 inline-flex items-center text-sm underline">
          Back to dashboard
        </Link>
        {children}
      </div>
    </WorkspaceShell>
  );
}

function ContractView({ contract }: { contract: ToolContract }) {
  usePageTitle(contract.title);
  const resultsId = useId();
  return (
    <>
      <h1 className="text-xl font-semibold">{contract.title}</h1>
      <div className="mt-4 grid items-start gap-4 lg:grid-cols-2">
        <form aria-label="Inputs" onSubmit={(event) => event.preventDefault()} className="min-w-0 space-y-4">
          {toolSections(contract).map(({ title, fields }, index) => (
            <section key={index} className={PANEL}>
              <h2 className="mb-3 text-base font-semibold">{title}</h2>
              <div className="space-y-4">
                {fields.map((field) => (
                  <FieldRow key={field.name} field={field} />
                ))}
              </div>
            </section>
          ))}
        </form>
        <section className={PANEL}>
          <h2 id={resultsId} className="mb-3 text-base font-semibold">
            Results
          </h2>
          <ul aria-labelledby={resultsId} className="space-y-2">
            {contract.results.map((result) => (
              <li key={result.kind} className="rounded-md border border-token-border p-3 text-sm">
                <p className="font-medium">{result.title}</p>
                <p className="text-token-muted">
                  {VIEWER_LABELS[result.viewer]} · {result.media_type}
                </p>
              </li>
            ))}
          </ul>
        </section>
      </div>
    </>
  );
}

function LoadFailure({ error, onRetry }: { error: unknown; onRetry: () => void }) {
  usePageTitle("Tool Unavailable");
  return (
    <div className={PANEL}>
      <h1 className="text-xl font-semibold">Tool Unavailable</h1>
      <p role="alert" className="my-3 break-words text-sm">
        {describeApiError(error, "Tool contract", "The tool could not be loaded.")}
      </p>
      <Button onClick={onRetry}>Retry</Button>
    </div>
  );
}

function ToolLoader({ toolId, onRetry }: { toolId: string; onRetry: () => void }) {
  const [contract, setContract] = useState<ToolContract | null>(null);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    const controller = new AbortController();
    const unlessLeft = (apply: () => void) => {
      if (!controller.signal.aborted) apply();
    };
    fetchToolContract(toolId, controller.signal).then(
      (loaded) => unlessLeft(() => setContract(loaded)),
      (reason: unknown) => unlessLeft(() => setError(reason)),
    );
    return () => controller.abort();
  }, [toolId]);

  if (contract) {
    return (
      <Frame>
        <ContractView contract={contract} />
      </Frame>
    );
  }
  if (error instanceof ApiHttpError && error.status === 404) {
    return <NotFoundPage />;
  }
  if (error) {
    return (
      <Frame>
        <LoadFailure error={error} onRetry={onRetry} />
      </Frame>
    );
  }
  return (
    <Frame>
      <p role="status">Loading tool…</p>
    </Frame>
  );
}

export function ToolPage() {
  const { toolId = "" } = useParams();
  const [attempt, setAttempt] = useState(0);
  return (
    <ToolLoader key={`${attempt}:${toolId}`} toolId={toolId} onRetry={() => setAttempt(attempt + 1)} />
  );
}
