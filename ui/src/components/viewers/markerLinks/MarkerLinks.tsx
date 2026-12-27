import { Button } from "../../ui/Button";
import { Select } from "../../ui/Select";
import type { useMarkerLinks } from "./useMarkerLinks";

type Editor = ReturnType<typeof useMarkerLinks>;

// A disabled button loses keyboard focus, so a used-up button only ignores presses.
const IDLE = "aria-disabled:cursor-not-allowed aria-disabled:opacity-50";

function Controls({ editor }: { editor: Editor }) {
  const { joints, name, error, reading } = editor;
  const from = joints.find((joint) => joint.name === name);
  const connected = joints.filter((joint) => joint.parent !== null);
  const option = (joint: Editor["joints"][number]) =>
    <option key={joint.name} value={joint.name}>{joint.name}</option>;

  return (
    <section aria-label="Edit Marker Links" className="mt-2 space-y-3 rounded border border-token-border p-3">
      <p>Draw one line from each marker to its parent. A link is a visual guide.
        Confirm the anatomy and marker placement before interpreting it.</p>
      <div className="grid gap-2 sm:grid-cols-2">
        <label className="min-w-0">
          From Marker
          <Select className="block w-full" value={name} disabled={!!reading}
            onChange={(e) => editor.select(e.target.value)}>
            {joints.map(option)}
          </Select>
        </label>
        <label className="min-w-0">
          Connect To
          <Select className="block w-full" value={from?.parent ?? ""} disabled={!!reading}
            onChange={(e) => editor.connect(e.target.value || null)}>
            <option value="">No connection</option>
            {joints.filter((joint) => joint.name !== name).map(option)}
          </Select>
        </label>
      </div>
      {error && <p role="alert">{error}</p>}
      <p role="status">{reading ? "Reading template…" :
        connected.length + (connected.length === 1 ? " link" : " links")}</p>
      {connected.length > 0 &&
        <ul className="max-h-36 overflow-y-auto text-xs">
          {connected.map((joint) => <li key={joint.name}>{joint.name} → {joint.parent}</li>)}
        </ul>}
      <div className="flex flex-wrap gap-2">
        <Button variant="secondary" className={IDLE} disabled={!!reading}
          aria-disabled={!editor.canUndo || undefined} onClick={editor.undo}>
          Undo Link Edit
        </Button>
        <Button variant="secondary" className={IDLE} disabled={!!reading}
          aria-disabled={!editor.canRestore || undefined} onClick={editor.restore}>
          Restore Original Links
        </Button>
        <Button variant="secondary" disabled={!!reading} onClick={editor.save}>Save Link Template</Button>
      </div>
      <p className="text-xs">Templates contain all marker names and their links. Check labels for
        personal information before sharing. Load only on clips with the same marker definitions.</p>
      <label className="block">
        Load Link Template
        <input className="sidekick-focus-ring block min-h-11 w-full py-2" type="file"
          accept=".json,application/json" onChange={(event) => {
            const file = event.currentTarget.files?.[0];
            event.currentTarget.value = "";
            if (file) void editor.load(file);
          }} />
      </label>
    </section>
  );
}

export function MarkerLinks({ editor }: { editor: Editor }) {
  return (
    <div className="mt-2">
      <Button variant="secondary" aria-expanded={editor.open} onClick={editor.toggle}>
        Marker Links
      </Button>
      {editor.canRestore && <span className="ml-2 text-xs">Custom links active</span>}
      {editor.open && <Controls editor={editor} />}
    </div>
  );
}
