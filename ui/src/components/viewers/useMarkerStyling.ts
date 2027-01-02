import { useMemo, useState } from "react";
import { appearance, DEFAULT_MARKERS, type MarkerStyle } from "../visualization/markerStyle";
import type { KinematicsDocument } from "./kinematicsDocument";

interface Settings {
  data: KinematicsDocument;
  open: boolean;
  style: MarkerStyle;
  explicitGrid: boolean;
}

/** Share one floor choice across panels. Only infer it until the coach overrides it. */
export function useMarkerStyling(
  data: KinematicsDocument,
  links: KinematicsDocument["joints"],
  ribbonOpen: boolean,
) {
  const initial = { data, open: false, style: DEFAULT_MARKERS, explicitGrid: false };
  const [saved, save] = useState<Settings>(initial);
  const settings = saved.data === data ? saved : initial;
  if (saved.data !== data) save(initial);
  const grid = settings.explicitGrid ? settings.style.grid : !ribbonOpen;
  const style = useMemo(() => ({ ...settings.style, grid }), [settings.style, grid]);
  const look = useMemo(() => appearance(links, style), [links, style]);

  function update(next: MarkerStyle) {
    const explicitGrid = settings.explicitGrid || next.grid !== grid || next === DEFAULT_MARKERS;
    save({ ...settings, style: next, explicitGrid });
  }

  return {
    look,
    panel: {
      data,
      style,
      neighbors: look.neighbors,
      open: settings.open,
      show: (open: boolean) => save({ ...settings, open }),
      update,
    },
    focus: (name: string) => save({ ...settings, open: true, style: { ...style, focus: name } }),
    toggleGrid: () => update({ ...style, grid: !grid }),
  };
}
