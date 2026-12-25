/**
 * Generic tool page (#17283, epic #17252): renders any tool from its served
 * contract. Nothing here may depend on which tool it is; `toolId` only selects
 * the contract to fetch.
 */

import { useEffect, useId, useRef, useState, type AriaAttributes, type FormEvent, type ReactNode } from "react";
import { Link, useParams } from "react-router";
import { ApiHttpError, describeApiError } from "@/api/fetch";
import {
  fetchToolContract,
  toolSections,
  type ToolContract,
  type ToolField,
  type ViewerKind,
} from "@/api/toolContract";
import { collectInputs } from "@/api/toolInputs";
import { inputErrors, type ToolRun } from "@/api/toolRuns";
import { WorkspaceShell } from "@/components/layout/WorkspaceShell";
import { Button, Input, Select } from "@/components/ui";
import { NotFoundPage } from "./NotFound";
import { ToolResult } from "./ToolResult";
import { useToolRun } from "./useToolRun";
import { usePageTitle } from "@/utils/usePageTitle";

const VIEWER_LABELS: Record<ViewerKind, string> = {
  dispersion_chart: "Dispersion chart",
  kinematics_3d: "3D kinematics",
  report_preview: "Report preview",
  download: "Download",
};
const PANEL = "min-w-0 rounded-md border border-token-border bg-surface p-4";
const ERROR_TEXT = "text-[color:var(--sidekick-color-error)]";

function labelText({ label, unit, required }: ToolField): string {
  return `${label}${unit ? ` (${unit})` : ""}${required ? " (required)" : ""}`;
}

interface ControlProps {
  field: ToolField;
  id: string;
  aria: Pick<AriaAttributes, "aria-describedby" | "aria-invalid">;
}

function SliderControl({ field, id, aria }: ControlProps) {
  const [value, setValue] = useState(Number(field.defaultValue ?? field.minimum));
  return (
    <div className="flex items-center gap-3">
      <input
        type="range"
        id={id}
        name={field.name}
        {...aria}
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

function FieldControl({ field, id, aria }: ControlProps) {
  const { control, name, required, defaultValue } = field;
  const common = { id, name, required, ...aria, className: "w-full" };
  const initial = defaultValue === undefined ? undefined : String(defaultValue);
  const bounded = field.minimum !== undefined && field.maximum !== undefined;
  if (control === "slider" && bounded) {
    return <SliderControl field={field} id={id} aria={aria} />;
  }
  switch (control) {
    case "select":
      return (
        <Select
          {...common}
          multiple={field.multiple}
          defaultValue={field.multiple ? [defaultValue ?? []].flat().map(String) : (initial ?? "")}
        >
          {!field.multiple && <option value="">Select…</option>}
          {field.options.map((option) => (
            <option key={String(option)} value={String(option)}>
              {String(option)}
            </option>
          ))}
        </Select>
      );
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

function FieldRow({ field, error }: { field: ToolField; error?: string }) {
  const id = useId();
  const helpId = field.help && `${id}-help`;
  const errorId = error && `${id}-error`;
  const aria = {
    "aria-describedby": [helpId, errorId].filter(Boolean).join(" ") || undefined,
    "aria-invalid": error ? true : undefined,
  };
  const label = labelText(field);
  const note = (noteId?: string, content?: string, color = "text-token-muted") =>
    content && <p id={noteId} className={`mt-1 break-words text-xs ${color}`}>{content}</p>;
  const help = <>{note(helpId, field.help)}{note(errorId, error, ERROR_TEXT)}</>;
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
                {...aria}
                aria-describedby={errorId}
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
            {...aria}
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
      <FieldControl field={field} id={id} aria={aria} />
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

/** What is wrong with the run as a whole; "" when nothing, or only inputs with a field here. */
function runProblem(run: ToolRun | null, error: unknown, fieldNames: string[]): string {
  if (run?.status === "failed") return `Run failed: ${run.error}`;
  if (!error) return "";
  const elsewhere = inputErrors(error)?.filter(({ field }) => !fieldNames.includes(field));
  if (elsewhere) return elsewhere.map(({ field, message }) => (field ? `${field}: ${message}` : message)).join("; ");
  const reason = describeApiError(error, "Tool run", "The tool could not be run.");
  const unrunnable = error instanceof ApiHttpError && error.status === 409;
  return unrunnable ? `This tool cannot be run from here yet: ${reason}` : reason;
}

function ContractView({ contract }: { contract: ToolContract }) {
  usePageTitle(contract.title);
  const resultsId = useId();
  const formId = useId();
  const form = useRef<HTMLFormElement>(null);
  const { run, error, active, start, cancel } = useToolRun(contract.tool_id);
  const sections = toolSections(contract);
  const names = sections.flatMap(({ fields }) => fields.map(({ name }) => name));
  const problem = runProblem(run, error, names);
  const errorAt = (name: string) =>
    inputErrors(error)?.filter(({ field }) => field === name).map(({ message }) => message).join("; ");
  const results = run?.status === "completed" && new Map(Object.entries(run.results ?? {}));

  useEffect(() => {
    if (error) form.current?.querySelector<HTMLElement>("[aria-invalid]")?.focus();
  }, [error]);

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void start(collectInputs(contract, event.currentTarget));
  };
  return (
    <>
      <h1 className="text-xl font-semibold">{contract.title}</h1>
      <div className="mt-4 grid items-start gap-4 lg:grid-cols-2">
        <form ref={form} id={formId} aria-label="Inputs" onSubmit={submit} className="min-w-0 space-y-4">
          {sections.map(({ title, fields }, index) => (
            <section key={index} className={PANEL}>
              <h2 className="mb-3 text-base font-semibold">{title}</h2>
              <div className="space-y-4">
                {fields.map((field) => (
                  <FieldRow key={field.name} field={field} error={errorAt(field.name)} />
                ))}
              </div>
            </section>
          ))}
        </form>
        {/* Sticky, so that Run and its status stay in view beside a long form. */}
        <section aria-labelledby={resultsId} className={`${PANEL} lg:sticky lg:top-0`}>
          <h2 id={resultsId} className="mb-3 text-base font-semibold">
            Results
          </h2>
          <div className="mb-3 flex flex-wrap items-center gap-3 text-sm">
            <Button type="submit" form={formId} disabled={active}>Run</Button>
            {active && run && (
              <>
                <Button variant="secondary" onClick={() => void cancel()}>Cancel</Button>
                <progress aria-label="Run Progress" max={100} value={run.progress_percent} className="min-w-0 flex-1" />
              </>
            )}
            <p role="status">{run ? `Run ${run.status}` : active && "Starting run…"}</p>
            {problem && <p role="alert" className={`w-full break-words ${ERROR_TEXT}`}>{problem}</p>}
          </div>
          <ul aria-labelledby={resultsId} className="space-y-2">
            {contract.results.map((result) => (
              <li key={result.kind} className="rounded-md border border-token-border p-3 text-sm">
                <p className="font-medium">{result.title}</p>
                <p className="text-token-muted">
                  {VIEWER_LABELS[result.viewer]} · {result.media_type}
                </p>
                {results && <ToolResult toolId={contract.tool_id} hint={result} value={results.get(result.kind)} />}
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
