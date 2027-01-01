import { createContext, useContext, useState, type ReactNode } from 'react';
import { Button } from '@/components/ui/Button';

const names = {
  timing: 'Event timing',
  phase: 'Phase checkpoints',
  peaks: 'Sustained peaks',
  area: 'Signal area timing',
  group: 'Reference group',
  sheet: 'Event sheet',
};
type Tool = keyof typeof names;
const all = Object.keys(names) as Tool[];
const layouts: Record<string, Tool[]> = {
  'All Tools': all,
  Timing: ['timing', 'phase', 'area'],
  Measurement: ['peaks', 'area', 'phase'],
  Lesson: ['group', 'sheet'],
};
const Visible = createContext<readonly Tool[]>(all);

/** Keep controls and local recordings mounted when a layout only changes visibility. */
export function ToolSlot({ tool, children }: { tool: Tool; children: ReactNode }) {
  const enabled = useContext(Visible);
  return <div hidden={!enabled.includes(tool)}>{children}</div>;
}

type Choices = { enabled: Tool[]; set: (next: Tool[]) => void };

function Layout({ enabled, set }: Choices) {
  const [open, toggle] = useState(false);
  function change(tool: Tool) {
    set(enabled.includes(tool) ? enabled.filter(key => key !== tool) : [...enabled, tool]);
  }
  const matches = (tools: Tool[]) =>
    enabled.length === tools.length && tools.every(tool => enabled.includes(tool));
  const active = Object.entries(layouts).find(([, tools]) => matches(tools))?.[0] ?? 'Custom';
  return <div className="rounded-lg border border-token-border p-3">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <Button variant="secondary" aria-expanded={open} onClick={() => toggle(!open)}>
        Choose Review Tools
      </Button>
      <span className="text-xs">{active} · {enabled.length} of {all.length} enabled</span>
    </div>
    {open && <div className="mt-3 space-y-3">
      <div role="group" aria-label="Comparison Layout" className="flex flex-wrap gap-2">
        {Object.entries(layouts).map(([label, tools]) => <Button
          key={label} variant={active === label ? 'primary' : 'secondary'}
          aria-pressed={active === label} onClick={() => set(tools)}
        >{label}</Button>)}
      </div>
      <fieldset className="grid gap-x-4 sm:grid-cols-2 lg:grid-cols-3">
        <legend className="font-semibold">Include when data permits</legend>
        {all.map(tool => <label key={tool} className="flex min-h-11 items-center gap-2">
          <input type="checkbox" checked={enabled.includes(tool)} onChange={() => change(tool)}
            aria-label={'Show ' + names[tool].toLowerCase()} />
          {names[tool]}
        </label>)}
      </fieldset>
      <p className="text-xs">Hidden tools keep their selections and recordings.
        Clear Clips removes both recordings and the reference group.
        Layout choices last until you leave this view.</p>
    </div>}
  </div>;
}

/** A standalone player can always use the group tool without loading a second clip. */
export function ReviewTools({ paired, children }: { paired: boolean; children: ReactNode }) {
  const [enabled, set] = useState(all);
  return <Visible.Provider value={paired ? enabled : all}>
    {paired && <Layout enabled={enabled} set={set} />}
    {children}
  </Visible.Provider>;
}
