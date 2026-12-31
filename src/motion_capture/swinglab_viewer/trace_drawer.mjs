/** Which joint traces are shown, in which colors (#17964). */

/** Hues at least 27 CIE76 units apart in normal, protan, deutan and tritan vision, and 4.5:1 on the stage.
 * Orange is last because interpolated bridges are amber. */
export const TRACE_PALETTE = Object.freeze([0x80ff80, 0xbcd9f5, 0xd24dff, 0xffff1a, 0xff1a53, 0x398fac, 0xdfaf9f, 0xff8c1a]);
/** The same rules for the light stage, where the hues above are too pale. */
export const LIGHT_TRACE_PALETTE = Object.freeze([0x3300ff, 0xcc1100, 0x8833cc, 0x000066, 0x556655, 0xaa3399, 0x550000, 0x330033]);
export const SOFT_TRACE_LIMIT = 6;
const GROUPS = Object.freeze([
  ['Club and hands', ['Club', 'LHand', 'RHand']],
  ['Trunk and head', ['Head', 'UprBody', 'Pelvis']],
  ['Arms', ['LUprArm', 'RUprArm']],
  ['Legs', ['LShin', 'LFoot', 'RShin', 'RFoot']],
]);
const LABELS = Object.freeze({ Hand: 'hand', UprArm: 'upper arm', Shin: 'shin', Foot: 'foot', UprBody: 'Upper body' });
export const TRACE_PRESETS = Object.freeze(['Club+Hands', 'Kinematic Sequence', 'Lower Body', 'Clear']);

/** Readable name of an RW3 item; an unknown item keeps its own name. */
export function jointLabel(item) {
  const part = LABELS[item.slice(1)];
  if (part && 'LR'.includes(item[0])) return `${item[0] === 'L' ? 'Left' : 'Right'} ${part}`;
  return LABELS[item] ?? item;
}

/** Present items by anatomical group, in display order; anything unknown goes under Other. */
export function groupItems(items) {
  const known = GROUPS.map(([name, members]) => ({ name, items: members.filter((item) => items.includes(item)) }));
  const other = items.filter((item) => !GROUPS.some(([, members]) => members.includes(item)));
  return [...known, { name: 'Other', items: other }].filter((group) => group.items.length > 0);
}

/** At its fastest the club moves toward the target, which is the lead side; null when it cannot be told. */
export function leadSide(tracks) {
  const [club, left, right] = ['Club', 'LUprArm', 'RUprArm'].map((name) => tracks.find(({ item }) => item === name));
  if (!club || !left || !right) return null;
  let fastest = 0, toward = 0;
  for (let f = 1; f < club.frames; f++) {
    if (![club.valid[f - 1], club.valid[f], left.valid[f], right.valid[f]].every(Boolean)) continue;
    const step = [0, 1].map((k) => club.positions[3 * f + k] - club.positions[3 * f - 3 + k]), speed = Math.hypot(...step);
    if (speed <= fastest) continue;
    fastest = speed;
    toward = step.reduce((sum, v, k) => sum + v * (left.positions[3 * f + k] - right.positions[3 * f + k]), 0);
  }
  return toward === 0 ? null : toward > 0 ? 'L' : 'R';
}

/** Items of a named preset that this capture has. */
export function presetItems(name, tracks) {
  const lead = leadSide(tracks), wanted = {
    'Club+Hands': ['Club', 'LHand', 'RHand'],
    'Kinematic Sequence': ['Pelvis', 'UprBody', ...(lead ? [`${lead}UprArm`] : []), 'Club'],
    'Lower Body': ['Pelvis', 'LShin', 'LFoot', 'RShin', 'RFoot'],
    Clear: [],
  }[name];
  if (!wanted) throw new RangeError(`Unknown trace preset '${name}'.`);
  return wanted.filter((item) => tracks.some((track) => track.item === item));
}

/** Active traces. A joint keeps its color while active; the lowest free hue goes to the next one. */
export function createSelection() {
  const slots = new Map();
  const freeSlot = () => { const used = new Set(slots.values()); let slot = 0; while (used.has(slot)) slot++; return slot; };
  const toggle = (item, on) => { if (!on) slots.delete(item); else if (!slots.has(item)) slots.set(item, freeSlot()); };
  return {
    toggle,
    replace(items) { slots.clear(); items.forEach((item) => toggle(item, true)); },
    items: () => [...slots.keys()],
    color(item, onLight = false) {
      const palette = onLight ? LIGHT_TRACE_PALETTE : TRACE_PALETTE;
      return slots.has(item) ? palette[slots.get(item) % palette.length] : null;
    },
    warning: () => (slots.size > SOFT_TRACE_LIMIT ? `${slots.size} traces are hard to tell apart; ${SOFT_TRACE_LIMIT} or fewer read best.` : ''),
  };
}
