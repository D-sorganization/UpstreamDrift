/** Synthetic receipt with distinct maxima that do not belong to one pose. */
function line(top: number, impact: number, peak: number, points: string[] | null = null) {
  return {
    status: 'ok',
    reason: null as string | null,
    points,
    valid_fraction: 1,
    filled_marker_frames: 0,
    address_deg: 0,
    top_deg: top as number | null,
    impact_deg: impact as number | null,
    max_backswing_deg: peak,
  };
}
function source(label: string) {
  return {
    source: label,
    pelvis: line(40, -42, 46, ['WaistLeft', 'WaistRight']),
    upper_trunk: line(89, -11, 93, ['BackLeft', 'BackRight']),
    shoulder_girdle: line(101, -5, 105, ['LShoulderBack', 'RShoulderBack']),
    x_factor: line(49, 31, 59),
    x_factor_shoulder_girdle: line(61, 37, 72),
  };
}
export function turnFixture() {
  return {
    schema: 'turn_block/v1',
    event_times_s: { address: 0.2, top: 1, impact: 1.24 },
    markers: source('capture_markers'),
    model: source('example_fk'),
  };
}
