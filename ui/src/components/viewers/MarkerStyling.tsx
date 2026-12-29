import { Button } from "../ui/Button";
import { Select } from "../ui/Select";
import {
  ACCENTS,
  DEFAULT_MARKERS,
  SIZES,
  WEIGHTS,
  type MarkerStyle,
} from "../visualization/markerStyle";
import type { KinematicsDocument } from "./kinematicsDocument";

interface Props {
  data: KinematicsDocument;
  style: MarkerStyle;
  neighbors: Set<string>;
  open: boolean;
  show: (open: boolean) => void;
  update: (style: MarkerStyle) => void;
}

export function MarkerStyling({ data, style, neighbors, open, show, update }: Props) {
  const field = "flex min-w-0 flex-auto flex-col gap-1";
  return (
    <div className="mt-3 space-y-2">
      <Button variant="secondary" aria-expanded={open} onClick={() => show(!open)}>
        Marker Styling
      </Button>
      {open && (
        <>
          <div className="flex flex-wrap items-end gap-3">
            <label className={field}>
              Marker Size
              <Select
                aria-label="Marker Size"
                value={style.size}
                onChange={(e) => update({ ...style, size: +e.target.value })}
              >
                {SIZES.map((v) => (
                  <option key={v} value={v}>
                    {v * 100}%
                  </option>
                ))}
              </Select>
            </label>
            <label className={field}>
              Link Weight
              <Select
                aria-label="Link Weight"
                value={style.width}
                onChange={(e) => update({ ...style, width: +e.target.value })}
              >
                {WEIGHTS.map((v) => (
                  <option key={v} value={v}>
                    {v} px
                  </option>
                ))}
              </Select>
            </label>
            <label className={field}>
              Focus Marker
              <Select
                aria-label="Focus Marker"
                value={style.focus ?? ""}
                onChange={(e) => update({ ...style, focus: e.target.value || null })}
              >
                <option value="">No focus</option>
                {data.joints.map(({ name }) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </Select>
            </label>
            {style.focus && (
              <>
                <label className={field}>
                  Accent
                  <Select
                    aria-label="Accent"
                    value={style.accent}
                    onChange={(e) => update({ ...style, accent: e.target.value })}
                  >
                    {Object.entries(ACCENTS).map(([name, color]) => (
                      <option key={name} value={color}>
                        {name}
                      </option>
                    ))}
                  </Select>
                </label>
                <label className="flex min-h-11 items-center gap-2">
                  <input
                    type="checkbox"
                    checked={style.dim}
                    onChange={() => update({ ...style, dim: !style.dim })}
                  />
                  Dim Other Markers
                </label>
              </>
            )}
            <label className="flex min-h-11 items-center gap-2">
              <input type="checkbox" checked={style.grid} onChange={() => update({ ...style, grid: !style.grid })} />
              Floor and Axes
            </label>
            <Button variant="secondary" onClick={() => update(DEFAULT_MARKERS)}>
              Reset Styling
            </Button>
          </div>
          {style.focus && (
            <p>
              {neighbors.size ? "Connected to " + [...neighbors].join(", ") : "No direct links"}
            </p>
          )}
          <p className="text-xs">
            Styling affects only the 3D scene. Size is relative to the default marker. Focus
            enlarges the selected marker and thickens its direct links.
          </p>
        </>
      )}
    </div>
  );
}
