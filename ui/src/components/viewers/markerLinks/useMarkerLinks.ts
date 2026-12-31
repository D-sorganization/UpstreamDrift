import { useState } from "react";
import { saveBlob } from "@/utils/saveBlob";
import { changeLink, linksJson, readLinks, type Joints } from "./links";

function initial(source: Joints) {
  return {
    source, history: [source], name: source[0].name, open: false, error: "",
    reading: undefined as File | undefined,
  };
}

type State = ReturnType<typeof initial>;

function edited(state: State, next: Joints): State {
  return {
    ...state, history: [next, ...state.history.slice(0, 20)], reading: undefined, error: "",
  };
}

function checkSize(file: Blob) {
  if (file.size > 256 * 1024) throw new RangeError("Template exceeds 256 KiB");
}

function message(error: unknown) {
  return error instanceof TypeError || error instanceof RangeError
    ? error.message : "Could not read or save this marker template.";
}

/** A recording owns its own link edits. A stale file read cannot edit a new drawing. */
export function useMarkerLinks(source: Joints) {
  const [state, set] = useState(() => initial(source));
  const active = state.source === source ? state : initial(source);
  if (state.source !== source) set(active);
  const { history, name, open, reading, error } = active;
  const joints = history[0];
  const custom = joints.some((joint, index) => joint.parent !== source[index].parent);

  function connect(parent: string | null) {
    try {
      set(edited(active, changeLink(joints, name, parent)));
    } catch (cause) {
      set({ ...active, error: message(cause), reading: undefined });
    }
  }

  async function load(file: File) {
    const pending = { ...active, reading: file, error: "" };
    set(pending);
    try {
      checkSize(file);
      const next = readLinks(await file.text(), source);
      set((now) => now === pending ? edited(now, next) : now);
    } catch (cause) {
      set((now) => now === pending ? { ...now, reading: undefined, error: message(cause) } : now);
    }
  }

  function save() {
    try {
      const blob = new Blob([linksJson(joints)], { type: "application/json" });
      checkSize(blob);
      saveBlob(blob, "marker-links.json");
    } catch (cause) {
      set({ ...active, reading: undefined, error: message(cause) });
    }
  }

  return {
    joints, name, open, reading, error, connect, load, save,
    toggle: () => set({ ...active, open: !open, reading: undefined, error: "" }),
    select: (name: string) => set({ ...active, name, reading: undefined, error: "" }),
    canUndo: history.length > 1,
    undo: () => {
      if (history.length > 1) set({ ...active, history: history.slice(1), error: "", reading: undefined });
    },
    canRestore: custom,
    restore: () => {
      if (custom) set(edited(active, source));
    },
  };
}
