/** One result of a completed tool run, in the viewer its contract names (#17335). */

import { lazy, Suspense, useEffect, useRef, type ComponentType } from "react";
import type { ResultHint } from "@/api/toolContract";

// Lazy, so that a tool loads only the chart or 3D code its results need.
const viewer = (load: () => Promise<ComponentType<{ document: unknown }>>) =>
  lazy(() => load().then((component) => ({ default: component })));
const VIEWERS = {
  dispersion_chart: viewer(() => import("@/components/viewers/DispersionChartViewer").then((m) => m.DispersionChartViewer)),
  kinematics_3d: viewer(() => import("@/components/viewers/KinematicsViewer").then((m) => m.KinematicsViewer)),
  report_preview: viewer(() => import("@/components/viewers/ReportPreviewViewer").then((m) => m.ReportPreviewViewer)),
};

interface ResultProps {
  toolId: string;
  hint: ResultHint;
  value: unknown;
}

function DownloadLink({ toolId, hint, value }: ResultProps) {
  const link = useRef<HTMLAnchorElement>(null);
  const type = hint.media_type;
  // Text of another type (a CSV table) is saved as it is, not as a JSON string.
  const plain = typeof value === "string" && !type.endsWith("json");
  const extension = plain ? (type === "text/csv" ? "csv" : "txt") : "json";
  const content = plain ? value : JSON.stringify(value, null, 2);
  useEffect(() => {
    const url = URL.createObjectURL(new Blob([content], { type }));
    if (link.current) link.current.href = url;
    return () => URL.revokeObjectURL(url);
  }, [content, type]);
  return (
    <a ref={link} download={`${toolId}-${hint.kind}.${extension}`} className="touch-target inline-flex items-center underline">
      Download {hint.title}
    </a>
  );
}

export function ToolResult(props: ResultProps) {
  const { hint, value } = props;
  if (value === undefined) return <p>No result</p>;
  if (hint.viewer === "download") return <DownloadLink {...props} />;
  const Viewer = VIEWERS[hint.viewer];
  return (
    <Suspense fallback={<p>Loading viewer…</p>}>
      <Viewer document={value} />
    </Suspense>
  );
}
