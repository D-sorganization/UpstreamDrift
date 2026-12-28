import { useState } from "react";
import { formatMetric, verdictBadgeClass, type MatchedSwingRun } from "@/api/matchedSwings";
import { Button } from "@/components/ui/Button";
import { Select } from "@/components/ui/Select";
import { compareEvidence, fourPlaces, relation } from "./comparison";

type Props = { visible: MatchedSwingRun[]; selected: MatchedSwingRun };

const NOTE = "border-l-2 border-(--sidekick-color-warning) pl-2";

function Receipt({ run, title }: { run: MatchedSwingRun; title: string }) {
  // Most rows carry one of these, and the two can hold the same text.
  const notes = [...new Set([run.qualification_note, run.reason])].filter((note) => note?.trim());
  const horizon = fourPlaces(run.horizon_s);
  const reported = fourPlaces(run.capabilities.horizon_s);
  return (
    <section className="min-w-0 rounded-md border border-token-border p-3 wrap-anywhere">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <strong>{title} · {run.engine}</strong>
        <span className={`rounded px-2 py-1 text-xs ${verdictBadgeClass(run.verdict)}`}>{run.verdict}</span>
      </div>
      <p>{run.capture || "No capture label"} · {run.lane} · {run.capabilities.candidate_profile?.trim() || "No profile"}</p>
      <p>Horizon {horizon ?? "—"} s
        {reported !== null && reported !== horizon && ` · Capabilities report ${reported} s`}</p>
      {notes.map((note) => <p key={note} className={NOTE}>{note}</p>)}
      <details>
        <summary className="cursor-pointer py-3">Identifiers</summary>
        <dl className="text-xs">
          <dt>Run</dt><dd>{run.id}</dd>
          <dt>Receipt</dt><dd>{run.receipt_sha256 || "—"}</dd>
          <dt>Candidate</dt><dd>{run.candidate_sha256 || "—"}</dd>
        </dl>
      </details>
    </section>
  );
}

type Row = ReturnType<typeof compareEvidence>["rows"][number];

function Fit({ row }: { row: Row }) {
  const { delta, scale, unit, left, right } = row;
  const signed = delta === null ? null : formatMetric(Math.abs(delta), unit);
  const sign = !signed || signed.startsWith("0.00") ? "" : (delta ?? 0) > 0 ? "+" : "−";
  return (
    <div className="space-y-1 border-t border-token-border py-2 tabular-nums">
      <div className="flex flex-wrap justify-between gap-1">
        <strong>{row.label} RMSE</strong>
        {signed !== null && <span>{sign}{signed}</span>}
      </div>
      {[left, right].map((n, i) => (
        <div key={i} className="grid grid-cols-[1rem_minmax(0,1fr)_6.5rem] items-center gap-2">
          <span>{i ? "B" : "A"}</span>
          <div>
            {scale !== null && <div aria-hidden="true" className="h-2 overflow-hidden rounded bg-(--sidekick-color-surface-raised)">
              {n !== null && <div className={i ? "h-full bg-(--sidekick-color-focus)" : "h-full bg-(--sidekick-color-text-muted)"}
                style={{ width: (scale ? 100 * n / scale : 0) + "%" }} />}
            </div>}
          </div>
          <span className="text-right wrap-anywhere">{n === null ? "Missing" : formatMetric(n, unit)}</span>
        </div>
      ))}
    </div>
  );
}

function Pair({ a, b }: { a: MatchedSwingRun; b: MatchedSwingRun }) {
  const [verified, setVerified] = useState(false);
  const { blocks, missingProfile, rows } = compareEvidence(a, b, verified);
  return (
    <>
      <div className="grid gap-2 lg:grid-cols-2">
        <Receipt run={a} title="A · Reference" />
        <Receipt run={b} title="B · Selected" />
      </div>
      <dl className="grid grid-cols-2 gap-1 text-xs">
        <dt>Candidate Key</dt><dd>{relation(a.candidate_sha256, b.candidate_sha256)}</dd>
        <dt>Receipt Key</dt><dd>{relation(a.receipt_sha256, b.receipt_sha256)}</dd>
      </dl>
      <p>Candidate keys can describe models or bundles. A matching label or key cannot
        identify the recording. Inspect both receipts before comparing fit.</p>
      {blocks.length ? (
        <p className={NOTE}>Bars and differences withheld · {blocks.join(" · ")}</p>
      ) : (
        <label className="flex min-h-11 items-center gap-2">
          <input type="checkbox" checked={verified} onChange={(e) => setVerified(e.target.checked)} />
          I verified the same recording, clock, marker sets and metric
          definitions in both receipts.
        </label>
      )}
      {missingProfile ? (
        <p>Review fit readings in each run separately. The ledger cannot establish a shared model profile.</p>
      ) : (
        <>
          <p className="text-xs">
            {!blocks.length && "Four marker errors share a zero-based length scale. Pelvis yaw uses a separate angular scale. "}
            The ledger fills Club from a marker set, a cluster or the final clubhead error, and some
            yaw entries are one difference instead of an RMSE.
            {verified && !blocks.length && " Differences are B minus A."}
            {" "}Fit describes reconstruction error. Qualification stays with each run.
          </p>
          {rows.map((row) => <Fit key={row.label} row={row} />)}
        </>
      )}
    </>
  );
}

function Choose({ selected, visible }: Props) {
  const [a, choose] = useState<MatchedSwingRun | null>(null);
  const [b, remember] = useState(selected);
  const choices = visible.filter((run) => run.id !== selected.id);
  if (b !== selected || (a && !choices.includes(a))) {
    remember(selected);
    choose(null);
    return null;
  }
  if (!choices.length) return <p>Show another run using the ledger filters.</p>;
  return (
    <div className="mt-2 space-y-3">
      <label className="block">
        Reference Run
        <Select className="block w-full min-w-0" value={a?.id ?? ""}
          onChange={(event) => choose(choices.find((run) => run.id === event.target.value) ?? null)}>
          <option value="">Choose a visible run</option>
          {choices.map((run) => (
            <option key={run.id} value={run.id}>{run.engine} · {run.lane} · {run.capture ?? "—"} · {run.verdict} · {run.id.slice(0, 12)}</option>
          ))}
        </Select>
      </label>
      {a && <Pair key={a.id} a={a} b={selected} />}
    </div>
  );
}

export function EvidencePanel(props: Props) {
  const [open, toggle] = useState(false);
  return (
    <section className="min-w-0 rounded border border-token-border bg-(--sidekick-color-surface) p-3 text-sm text-(--sidekick-color-text) lg:col-span-2">
      <Button variant="secondary" aria-expanded={open} onClick={() => toggle(!open)}>
        Compare Receipts
      </Button>
      {open && <Choose {...props} />}
    </section>
  );
}
