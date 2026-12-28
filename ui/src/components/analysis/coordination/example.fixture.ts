/** Short analytical motion with an adjustable duration and sample cadence. */
export function example(duration = 0.2) {
  const line = (left: string, right: string, degrees: (number | null)[]) => ({
    points: [left, right],
    degrees,
  });
  return {
    schema: 'downswing-turns/1',
    address_s: 0.1,
    first_index: 100,
    times_s: [0, 1, 2, 3, 4].map((i) => 1 + (i * duration) / 4),
    cadence_s: duration / 4,
    club_support: [3, 3, 3, 3, 3],
    pelvis: line('WaistLeft', 'WaistRight', [40, 32, 8, -10, -39]),
    upper_trunk: line('BackLeft', 'BackRight', [91, 89, 64, 31, -12]),
    shoulder_girdle: line('LShoulderBack', 'RShoulderBack', [104, 99, 80, 47, -8]),
  };
}
