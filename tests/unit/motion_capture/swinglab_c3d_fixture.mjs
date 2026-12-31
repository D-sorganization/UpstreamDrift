/** Build a deterministic, synthetic Intel-84 C3D payload. */
export function c3dFixture({ rate = 120, frames = 120, floating = false, labels = ['Club', 'LHand', 'RHand'], missing = -1, analog = false, units = 'mm' } = {}) {
  const nativePerMetre = { mm: 1000, cm: 100, m: 1 }[units.toLowerCase()];
  if (!nativePerMetre || !Number.isInteger(frames) || frames < 1 || frames > 2000 || rate <= 0 || !labels.length) throw new RangeError('Invalid fixture dimensions');
  const scale = floating ? -0.25 : 0.5, records = [];
  const group = (name, id) => records.push({ name, id: -id, group: true });
  const param = (id, name, value, kind = 'int', dims = []) => records.push({ id, name, value, kind, dims });
  group('POINT', 1);
  param(1, 'USED', labels.length); param(1, 'FRAMES', frames); param(1, 'DATA_START', 3);
  param(1, 'SCALE', scale, 'float'); param(1, 'RATE', rate, 'float');
  param(1, 'UNITS', units.toUpperCase(), 'char', [units.length]);
  param(1, 'X_SCREEN', '+X', 'char', [2]); param(1, 'Y_SCREEN', '+Z', 'char', [2]);
  const width = Math.max(...labels.map((s) => s.length));
  param(1, 'LABELS', labels.map((s) => s.padEnd(width)).join(''), 'labels', [width, labels.length]);
  group('ANALOG', 2); param(2, 'USED', analog ? 1 : 0);
  if (analog) { param(2, 'RATE', rate * 2, 'float'); param(2, 'LABELS', 'Dummy', 'labels', [5, 1]); }
  const encoded = records.map((r) => {
    const name = Buffer.from(r.name), prefix = Buffer.from([r.group ? -name.length : name.length, r.id]);
    if (r.group) return Buffer.concat([prefix, name, Buffer.alloc(2)]);
    const dt = r.kind === 'char' || r.kind === 'labels' ? -1 : r.kind === 'float' ? 4 : 2;
    const payload = Buffer.alloc(r.kind === 'float' ? 4 : r.kind === 'int' ? 2 : Buffer.byteLength(r.value));
    if (r.kind === 'float') payload.writeFloatLE(r.value); else if (r.kind === 'int') payload.writeInt16LE(r.value); else payload.write(r.value);
    return Buffer.concat([prefix, name, Buffer.alloc(2), Buffer.from([dt, r.dims.length, ...r.dims]), payload]);
  });
  for (let i = 0; i < encoded.length; i++) {
    const stepAt = 2 + Math.abs(encoded[i].readInt8(0));
    encoded[i].writeInt16LE(i + 1 < encoded.length ? encoded[i].length - stepAt : 0, stepAt);
  }
  const params = Buffer.concat([...encoded, Buffer.alloc(2)]);
  if (params.length > 508) throw new RangeError('Fixture parameters exceed one block');
  const words = labels.length * 4 + (analog ? 2 : 0), bytesPerWord = floating ? 4 : 2;
  const out = Buffer.alloc(1024 + frames * words * bytesPerWord);
  out[0] = 2; out[1] = 0x50; out[514] = 1; out[515] = 84; params.copy(out, 516);
  let at = 1024;
  const write = value => {
    if (floating) out.writeFloatLE(value, at);
    else out.writeInt16LE(Math.round(value), at);
    at += bytesPerWord;
  };
  for (let f = 0; f < frames; f++) {
    for (let m = 0; m < labels.length; m++) {
      const club = m === 0, xyz = club ? [1.2 * f / rate, 0, 1] : [0.15 * m, 0.1 * Math.sin(f / rate), 0.8 + 0.05 * m];
      const absent = club && f === missing;
      for (const x of xyz) write(x * nativePerMetre / (floating ? 1 : scale));
      write(absent ? -1 : 0x103);
    }
    if (analog) { write(f); write(f + 0.5); }
  }
  return out;
}
