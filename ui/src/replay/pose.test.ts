import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  REPLAY_POSE_SCHEMA_VERSION,
  parseReplayRecording,
  replayPlaybackTimes,
  replayTransformToThree,
  sampleReplayPose,
} from './pose';

// #15829 WP-1: the golden recording is pinned by digest so it cannot drift
// silently; replay must never write back into the recording it reads.
const FIXTURE_BYTES = readFileSync(resolve(__dirname, '__fixtures__/golden_swing_recording.json'));
const FIXTURE_SHA256 = 'cdc96106178da3816d1c7519a1a50bab891b97044c7e11d89119144babc6f74f';
const sha256 = (data: string | Buffer): string => createHash('sha256').update(data).digest('hex');

interface RawTransform {
  position_m: unknown[];
  quaternion_wxyz: unknown[];
}
interface RawRecording {
  schema_version: unknown;
  coordinate_frame: unknown;
  units: Record<string, unknown>;
  tracks: unknown[];
  impact_t_s: unknown;
  bind_pose_offsets: Record<string, RawTransform>;
  frames: { t_s: unknown; transforms: Record<string, RawTransform> }[];
}
const fixture = (): RawRecording => JSON.parse(FIXTURE_BYTES.toString('utf8'));
const golden = () => parseReplayRecording(fixture());

describe('replay pose contract (#15829 WP-1)', () => {
  it('pins the golden fixture under 200 KB', () => {
    expect(FIXTURE_BYTES.length).toBeLessThan(200 * 1024);
    expect(sha256(FIXTURE_BYTES)).toBe(FIXTURE_SHA256);
  });

  it('parses the golden recording with its declared contract', () => {
    const rec = golden();
    expect(rec.schema_version).toBe(REPLAY_POSE_SCHEMA_VERSION);
    expect(rec.tracks).toEqual(['body.pelvis', 'club', 'ball']);
    expect(rec.frames).toHaveLength(6);
    expect(rec.impact_t_s).toBe(0.73);
    expect(rec.bind_pose_offsets['body.pelvis'].position_m).toEqual([0, -0.02, 0]);
    expect(Object.isFrozen(rec.frames)).toBe(true);
  });

  it('samples identical impact transforms at 30, 60 and 144 Hz', () => {
    const rec = golden();
    const atImpact = sampleReplayPose(rec, rec.impact_t_s);
    for (const hz of [30, 60, 144]) {
      const times = replayPlaybackTimes(rec, hz);
      const hits = times.filter((t) => t === rec.impact_t_s);
      expect(hits).toHaveLength(1);
      expect(sampleReplayPose(rec, hits[0])).toEqual(atImpact);
      expect([times[0], times[times.length - 1]]).toEqual([0, 0.9]);
      expect(times.every((t, i) => i === 0 || t > times[i - 1])).toBe(true);
    }
    // Impact is a recorded frame, never a blend across the launch discontinuity.
    expect(atImpact).toEqual(rec.frames[4].transforms);
    expect(atImpact.ball.position_m).toEqual([0, 0, 0.0214]);
  });

  it('leaves the input recording byte-identical', () => {
    const raw = fixture();
    const before = sha256(JSON.stringify(raw));
    const rec = parseReplayRecording(raw);
    for (const hz of [30, 60, 144]) for (const t of replayPlaybackTimes(rec, hz)) sampleReplayPose(rec, t);
    expect(sha256(JSON.stringify(raw))).toBe(before);
  });

  it('returns stored transforms exactly at frame times and clamps outside the range', () => {
    const rec = golden();
    expect(sampleReplayPose(rec, 0.4)).toEqual(rec.frames[2].transforms);
    expect(sampleReplayPose(rec, -1)).toEqual(rec.frames[0].transforms);
    expect(sampleReplayPose(rec, 5)).toEqual(rec.frames[5].transforms);
  });

  it('interpolates position linearly and rotation by unit slerp', () => {
    const rec = golden();
    const mid = sampleReplayPose(rec, 0.1).club;
    const [a, b] = [rec.frames[0].transforms.club, rec.frames[1].transforms.club];
    mid.position_m.forEach((v, i) => expect(v).toBeCloseTo((a.position_m[i] + b.position_m[i]) / 2, 12));
    const [w, x, y, z] = mid.quaternion_wxyz;
    expect(Math.hypot(w, x, y, z)).toBeCloseTo(1, 12);
    // Club yaw goes -90 deg -> -54 deg about world z, so the midpoint is -72 deg.
    expect((2 * Math.atan2(z, w) * 180) / Math.PI).toBeCloseTo(-72, 6);
  });

  it('maps world Z-up transforms into the Three.js Y-up frame', () => {
    const h = Math.SQRT1_2;
    const { position, quaternion } = replayTransformToThree({ position_m: [1, 2, 3], quaternion_wxyz: [h, 0, 0, h] });
    expect(position.toArray()).toEqual([1, 3, -2]);
    // +90 deg about world z is +90 deg about Three's y axis.
    quaternion.toArray().forEach((v, i) => expect(v).toBeCloseTo([0, h, 0, h][i], 12));
  });

  const bad: [string, (r: RawRecording) => unknown, RegExp][] = [
    ['schema_version', (r) => (r.schema_version = 'replay_pose.v0'), /schema_version/],
    ['coordinate_frame', (r) => (r.coordinate_frame = 'world_y_up'), /coordinate_frame/],
    ['length unit', (r) => (r.units.length = 'mm'), /units\.length/],
    ['rotation unit', (r) => (r.units.rotation = 'euler_xyz'), /units\.rotation/],
    ['ball track', (r) => (r.tracks = ['body.pelvis', 'club']), /ball/],
    ['body track', (r) => (r.tracks = ['club', 'ball']), /body\./],
    ['duplicate track', (r) => r.tracks.push('club'), /duplicate/],
    ['time order', (r) => (r.frames[2].t_s = 0.2), /strictly increasing/],
    ['missing transform', (r) => delete r.frames[3].transforms.ball, /frames\[3\]\.transforms\.ball/],
    ['extra transform', (r) => (r.frames[3].transforms.extra = r.frames[3].transforms.ball), /unknown track/],
    ['non-unit quaternion', (r) => (r.frames[1].transforms.club.quaternion_wxyz = [1, 0, 0, 0.1]), /unit/],
    ['non-finite position', (r) => (r.frames[1].transforms.club.position_m[0] = null), /finite/],
    ['impact range', (r) => (r.impact_t_s = 1.5), /impact_t_s/],
    ['unrecorded impact', (r) => (r.impact_t_s = 0.75), /recorded frame/],
    ['bind-pose key', (r) => (r.bind_pose_offsets.club_face = r.bind_pose_offsets['body.pelvis']), /bind_pose_offsets/],
    ['single frame', (r) => (r.frames = r.frames.slice(0, 1)), /at least two/],
  ];
  it.each(bad)('rejects a bad %s', (_name, mutate, message) => {
    const raw = fixture();
    mutate(raw);
    expect(() => parseReplayRecording(raw)).toThrow(message);
  });

  it.each([0, -30, Number.NaN, Number.POSITIVE_INFINITY, 2000])('rejects playback rate %s', (hz) => {
    expect(() => replayPlaybackTimes(golden(), hz)).toThrow(/hz/);
  });

  it('rejects a non-finite sample time', () => {
    expect(() => sampleReplayPose(golden(), Number.NaN)).toThrow(/t_s/);
  });
});
