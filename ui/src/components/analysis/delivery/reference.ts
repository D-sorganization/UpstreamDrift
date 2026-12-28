/** Delivery angles use the actual target as zero, independently of camera position. */
export interface Delivery {
  hand: 'left' | 'right' | null;
  heading: number | null;
  speed: number | null;
  unit: 'mph' | 'm/s' | null;
  event: 'last_pre_contact' | 'explicit' | 'peak_clubhead_speed' | null;
  path: number | null;
  face: number | null;
  relative: number | null;
  attack: number | null;
  loft: number | null;
  spin: number | null;
}

/** Use only unambiguous fields from the versioned card. Never send them to the iframe. */
export function readReference(params: URLSearchParams): Delivery | null {
  const single = (field: string) => {
    const values = params.getAll(field);
    return values.length === 1 ? values[0] : null;
  };
  if (single('delivery') !== '1') return null;

  const scalar = (field: string, low: number, high: number) => {
    const text = single(field);
    if (!text || !/^-?\d+(?:\.\d+)?$/.test(text)) return null;
    const value = Number(text);
    return Number.isFinite(value) && low <= value && value <= high ? value : null;
  };
  const unit = single('speed_unit');
  const hand = single('hand');
  const event = single('event');
  const speedUnit = unit === 'mph' || unit === 'm/s' ? unit : null;
  return {
    hand: hand === 'left' || hand === 'right' ? hand : null,
    heading: scalar('heading_deg', -180, 180),
    speed: speedUnit ? scalar('clubhead_speed', 0, Number.MAX_VALUE) : null,
    unit: speedUnit,
    event:
      event === 'last_pre_contact' || event === 'explicit' || event === 'peak_clubhead_speed'
        ? event
        : null,
    path: scalar('club_path_deg', -180, 180),
    face: scalar('face_angle_deg', -180, 180),
    relative: scalar('face_to_path_deg', -180, 180),
    attack: scalar('attack_angle_deg', -90, 90),
    loft: scalar('dynamic_loft_deg', -90, 90),
    spin: scalar('spin_loft_deg', 0, 180),
  };
}

/** Shift the comparison aim right by a signed angle. Never move the source vectors. */
export function directions(card: Delivery, aim: number) {
  if (!Number.isFinite(aim) || Math.abs(aim) > 10) throw new RangeError('Aim outside ±10°.');
  function right(value: number | null, shift: number) {
    if (value === null || !card.hand) return null;
    const angle = (card.hand === 'left' ? -value : value) - shift;
    return angle < -180 ? angle + 360 : angle > 180 ? angle - 360 : angle;
  }
  return {
    path: right(card.path, aim),
    face: right(card.face, aim),
    relative: right(card.relative, 0),
  };
}

export type View = 'overhead' | 'vertical';

/** SVG offsets. Target up in plan and right in elevation. */
export function ray(view: View, angle: number, length: number): [number, number] {
  const rad = (Math.PI * angle) / 180;
  const forward = length * Math.cos(rad);
  const lateral = length * Math.sin(rad);
  return view === 'overhead' ? [lateral, -forward] : [forward, -lateral];
}

export function bearing(angle: number | null, view: View) {
  if (angle === null) return '—';
  if (angle === 0) return '0°';
  const side = view === 'overhead' ? ['left', 'right'] : ['down', 'up'];
  return Number(Math.abs(angle).toFixed(3)) + '° ' + side[Number(angle > 0)];
}
