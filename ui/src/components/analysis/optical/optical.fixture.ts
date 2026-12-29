/** Synthetic tab-delimited output in the motion_matching.trc_io writer layout. */
export function fileText() {
  const labels = ['LAnkleOut', 'RAnkleOut', 'LWristTop'];
  return [
    'PathFileType\t4\t(X/Y/Z)\tclip.trc',
    'DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames',
    '100\t100\t3\t3\tm\t100\t7\t3',
    'Frame#\tTime\t' + labels.map((name) => name + '\t\t').join('\t'),
    '\t\tX1\tY1\tZ1\tX2\tY2\tZ2\tX3\tY3\tZ3',
    '',
    ...[0, 1, 2].map((i) =>
      [7 + i, (40 + i) / 100, -0.25, 0, 0, 0.25, 0, 0, (i - 1) * 2, 1, 1].join('\t'),
    ),
    '',
  ].join('\n');
}
