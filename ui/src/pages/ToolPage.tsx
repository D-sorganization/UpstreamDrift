/**
 * One page for every tool that serves a contract (#17283).
 *
 * Title, groups, controls and results all come from the fetched contract; the
 * route's `toolId` is only passed to the fetch. Submitting a run and showing
 * results are later slices, so the controls hold their own values for now.
 */

import { useEffect, useId, useRef, useState } from "react";
import { Link, useParams } from "react-router";
import { describeApiError } from "@/api/fetch";
import {
  fetchToolContract,
  orderedFields,
  UnknownToolError,
  type ToolContract,
  type ToolField,
  type ViewerKind,
} from "@/api/toolContract";
import { ToolInput } from "@/components/tool/ToolInput";
import { Button } from "@/components/ui";
import { NotFoundPage } from "@/pages/NotFound";
import { usePageTitle } from "@/utils/usePageTitle";

const PANEL =
  "min-w-0 rounded-md border border-token-border bg-surface p-4 wrap-anywhere";

const VIEWER_TITLES: Record<ViewerKind, string> = {
  dispersion_chart: "Dispersion Chart",
  kinematics_3d: "3D Kinematics",
  report_preview: "Report Preview",
  download: "Download",
};

function FieldGroup({ title, fields }: { title: string; fields: ToolField[] }) {
  if (fields.length === 0) return null;
  return (
    <fieldset className={PANEL}>
      <legend className="px-1 text-base font-semibold">{title}</legend>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {fields.map((field) => (
          <ToolInput key={field.name} field={field} />
        ))}
      </div>
    </fieldset>
  );
}

function Tool({ contract }: { contract: ToolContract }) {
  const headingId = useId();
  const fields = orderedFields(contract);
  return (
    <>
      <h1 className="text-2xl font-bold">{contract.title}</h1>
      {contract.ui_hints.groups.map(({ id, title }) => (
        <FieldGroup
          key={id}
          title={title}
          fields={fields.filter(({ hint }) => hint?.group === id)}
        />
      ))}
      <FieldGroup
        title="Other Inputs"
        fields={fields.filter(({ hint }) => !hint?.group)}
      />
      <section aria-labelledby={headingId} className={PANEL}>
        <h2 id={headingId} className="text-base font-semibold">
          Results
        </h2>
        <p className="text-token-muted">
          What this tool produces. Runs cannot be started from this page yet.
        </p>
        <ul>
          {contract.results.map(({ kind, title, media_type, viewer }) => (
            <li
              key={kind}
              className="flex flex-wrap gap-x-3 border-t border-token-border py-2 first:mt-3"
            >
              <span className="font-semibold">{title}</span>
              <span className="text-token-muted">{media_type}</span>
              <span className="text-token-muted">
                Viewer: {VIEWER_TITLES[viewer]}
              </span>
            </li>
          ))}
        </ul>
      </section>
    </>
  );
}

type Load = "loading" | { contract: ToolContract } | { error: unknown };

function ToolLoader({ toolId }: { toolId: string }) {
  const [load, setLoad] = useState<Load>("loading");
  const [attempt, setAttempt] = useState(0);
  const main = useRef<HTMLElement>(null);
  const ready = typeof load === "object" && "contract" in load;
  usePageTitle(ready ? load.contract.title : "Tool");

  useEffect(() => {
    const request = new AbortController();
    const settle = (result: Load) => {
      if (!request.signal.aborted) setLoad(result);
    };
    fetchToolContract(toolId, request.signal).then(
      (contract) => settle({ contract }),
      (error: unknown) => settle({ error }),
    );
    return () => request.abort();
  }, [toolId, attempt]);

  function retry() {
    setLoad("loading");
    setAttempt(attempt + 1);
    main.current?.focus(); // The Retry button is about to disappear.
  }

  const failed = typeof load === "object" && "error" in load;
  if (failed && load.error instanceof UnknownToolError) {
    return <NotFoundPage reason="No tool contract matches" />;
  }
  return (
    <main
      ref={main}
      id="main-content"
      tabIndex={-1}
      className="h-dvh overflow-y-auto bg-canvas text-sm text-token-text"
    >
      {/* The bottom padding keeps the last row clear of the status badge. */}
      <div className="mx-auto flex max-w-4xl flex-col gap-4 p-4 pb-20">
        <Link
          to="/"
          className="sidekick-focus-ring inline-flex min-h-11 items-center self-start underline"
        >
          Back to Dashboard
        </Link>
        {load === "loading" && <p role="status">Loading Tool…</p>}
        {failed && (
          <div role="alert" className={PANEL}>
            <h1 className="text-lg font-bold">
              {load.error instanceof TypeError
                ? "Invalid Tool Contract"
                : "Tool Unavailable"}
            </h1>
            <p className="py-3">
              {describeApiError(load.error, "Tool contract", "Request failed.")}
            </p>
            <Button className="min-h-11" onClick={retry}>
              Retry
            </Button>
          </div>
        )}
        {ready && <Tool contract={load.contract} />}
      </div>
    </main>
  );
}

/** Route element of `/tools/:toolId`; the key drops state between tools. */
export function ToolPage() {
  const { toolId = "" } = useParams();
  return <ToolLoader key={toolId} toolId={toolId} />;
}
