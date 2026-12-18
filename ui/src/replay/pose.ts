/**
 * Replay pose contract (#15829 WP-1).
 *
 * Reads a read-only, versioned recording of timestamped world transforms
 * (golfer body segments, club, ball) exported from a simulation run and
 * samples it for presentation. MuJoCo stays authoritative: nothing here
 * writes back to the recording, and parsing deep-copies and freezes it.
 *
 * Contract: right-handed world Z-up, metres, seconds, unit quaternions
 * `[w, x, y, z]`. Every frame carries a transform for every declared track;
 * tracks include `club`, `ball` and at least one `body.<segment>`.
 * `impact_t_s` is a recorded frame time and playback at any rate lands on it
 * exactly, so the impact pose is identical at 30, 60 or 144 Hz.
 */
import * as THREE from 'three';
import { zUpToThreeYUp } from '@/types/ispScene';

export const REPLAY_POSE_SCHEMA_VERSION = 'replay_pose.v1' as const;
export const REPLAY_COORDINATE_FRAME = 'world_z_up' as const;
export const REPLAY_UNITS = { length: 'm', time: 's', rotation: 'quaternion_wxyz' } as const;
export const MAX_PLAYBACK_HZ = 1000;
const QUAT_UNIT_TOL = 1e-6;

export type Vec3 = [number, number, number];
export type QuatWxyz = [number, number, number, number];

export interface ReplayTransform {
  position_m: Vec3;
  quaternion_wxyz: QuatWxyz;
}

export type ReplayPose = Record<string, ReplayTransform>;

export interface ReplayFrame {
  t_s: number;
  transforms: ReplayPose;
}

export interface ReplayRecording {
  schema_version: typeof REPLAY_POSE_SCHEMA_VERSION;
  coordinate_frame: typeof REPLAY_COORDINATE_FRAME;
  units: typeof REPLAY_UNITS;
  tracks: readonly string[];
  impact_t_s: number;
  bind_pose_offsets: Readonly<ReplayPose>;
  frames: readonly ReplayFrame[];
}

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);

function finite(v: unknown, name: string): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) throw new Error(`${name} must be finite`);
  return v;
}

function finiteTuple(v: unknown, size: number, name: string): number[] {
  if (!Array.isArray(v) || v.length !== size) throw new Error(`${name} must have length ${size}`);
  return v.map((x, i) => finite(x, `${name}[${i}]`));
}

function parseTransform(v: unknown, name: string): ReplayTransform {
  if (!isRecord(v)) throw new Error(`${name} must be a transform object`);
  const position_m = Object.freeze(finiteTuple(v.position_m, 3, `${name}.position_m`)) as Vec3;
  const quaternion_wxyz = Object.freeze(finiteTuple(v.quaternion_wxyz, 4, `${name}.quaternion_wxyz`)) as QuatWxyz;
  const norm = Math.hypot(...quaternion_wxyz);
  if (Math.abs(norm - 1) > QUAT_UNIT_TOL) throw new Error(`${name}.quaternion_wxyz must be unit (norm=${norm})`);
  return Object.freeze({ position_m, quaternion_wxyz });
}

/** Parse one transform per track; `partial` allows tracks to be absent. */
function parsePose(v: unknown, tracks: readonly string[], name: string, partial: boolean): ReplayPose {
  if (!isRecord(v)) throw new Error(`${name} must be an object`);
  for (const key of Object.keys(v)) if (!tracks.includes(key)) throw new Error(`${name} names unknown track ${key}`);
  const pose: ReplayPose = {};
  for (const track of tracks) {
    if (!partial || track in v) pose[track] = parseTransform(v[track], `${name}.${track}`);
  }
  return Object.freeze(pose);
}

function parseTracks(v: unknown): readonly string[] {
  if (!Array.isArray(v) || v.some((t) => typeof t !== 'string' || t.length === 0)) {
    throw new Error('tracks must be a list of non-empty names');
  }
  const tracks = v as string[];
  if (new Set(tracks).size !== tracks.length) throw new Error('tracks must not contain duplicate names');
  for (const required of ['club', 'ball']) if (!tracks.includes(required)) throw new Error(`tracks must include ${required}`);
  if (!tracks.some((t) => t.startsWith('body.'))) throw new Error('tracks must include at least one body.<segment>');
  return Object.freeze([...tracks]);
}

/**
 * Validate and deep-freeze a recording. Preconditions are explicit throws;
 * the input object is never mutated. Postcondition: frame times strictly
 * increase and `impact_t_s` is one of them, so the impact pose is the
 * recorded one, never a blend across the ball-launch discontinuity.
 */
export function parseReplayRecording(raw: unknown): ReplayRecording {
  if (!isRecord(raw)) throw new Error('recording must be an object');
  if (raw.schema_version !== REPLAY_POSE_SCHEMA_VERSION) throw new Error(`schema_version must be ${REPLAY_POSE_SCHEMA_VERSION}`);
  if (raw.coordinate_frame !== REPLAY_COORDINATE_FRAME) throw new Error(`coordinate_frame must be ${REPLAY_COORDINATE_FRAME}`);
  if (!isRecord(raw.units)) throw new Error('units must be an object');
  for (const [key, want] of Object.entries(REPLAY_UNITS)) {
    if (raw.units[key] !== want) throw new Error(`units.${key} must be ${want}`);
  }
  const tracks = parseTracks(raw.tracks);
  if (!Array.isArray(raw.frames) || raw.frames.length < 2) throw new Error('frames must hold at least two frames');
  const frames = raw.frames.map((f: unknown, i: number): ReplayFrame => {
    if (!isRecord(f)) throw new Error(`frames[${i}] must be an object`);
    const t_s = finite(f.t_s, `frames[${i}].t_s`);
    return Object.freeze({ t_s, transforms: parsePose(f.transforms, tracks, `frames[${i}].transforms`, false) });
  });
  for (let i = 1; i < frames.length; i += 1) {
    if (!(frames[i].t_s > frames[i - 1].t_s)) throw new Error(`frames[${i}].t_s must be strictly increasing`);
  }
  const impact_t_s = finite(raw.impact_t_s, 'impact_t_s');
  if (!frames.some((f) => f.t_s === impact_t_s)) {
    throw new Error('impact_t_s must equal a recorded frame time (impact is never interpolated)');
  }
  return Object.freeze({
    schema_version: REPLAY_POSE_SCHEMA_VERSION,
    coordinate_frame: REPLAY_COORDINATE_FRAME,
    units: REPLAY_UNITS,
    tracks,
    impact_t_s,
    bind_pose_offsets: parsePose(raw.bind_pose_offsets ?? {}, tracks, 'bind_pose_offsets', true),
    frames: Object.freeze(frames),
  });
}

/** Shortest-arc spherical interpolation, renormalised to a unit quaternion. */
function slerp(a: QuatWxyz, b: QuatWxyz, u: number): QuatWxyz {
  const dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const sign = dot < 0 ? -1 : 1;
  const d = dot * sign;
  let [wa, wb] = [1 - u, u];
  if (d < 0.9995) {
    const theta = Math.acos(d);
    [wa, wb] = [Math.sin((1 - u) * theta) / Math.sin(theta), Math.sin(u * theta) / Math.sin(theta)];
  }
  const q = a.map((x, i) => wa * x + wb * sign * b[i]);
  const n = Math.hypot(...q);
  return q.map((x) => x / n) as QuatWxyz;
}

/**
 * Pose at `t_s`: stored transforms exactly at frame times, clamped outside
 * the recording, otherwise linear position and slerp rotation.
 */
export function sampleReplayPose(rec: ReplayRecording, t_s: number): ReplayPose {
  finite(t_s, 't_s');
  const { frames } = rec;
  if (t_s <= frames[0].t_s) return frames[0].transforms;
  if (t_s >= frames[frames.length - 1].t_s) return frames[frames.length - 1].transforms;
  let [lo, hi] = [0, frames.length - 1];
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t_s <= t_s) lo = mid;
    else hi = mid;
  }
  if (frames[lo].t_s === t_s) return frames[lo].transforms;
  const u = (t_s - frames[lo].t_s) / (frames[hi].t_s - frames[lo].t_s);
  const pose: ReplayPose = {};
  for (const track of rec.tracks) {
    const [a, b] = [frames[lo].transforms[track], frames[hi].transforms[track]];
    pose[track] = {
      position_m: a.position_m.map((x, i) => x + (b.position_m[i] - x) * u) as Vec3,
      quaternion_wxyz: slerp(a.quaternion_wxyz, b.quaternion_wxyz, u),
    };
  }
  return pose;
}

/**
 * Playback times at `hz` from the first to the last frame: `t0 + k / hz`
 * (no accumulated drift) plus `impact_t_s` and the final frame time exactly.
 * Postcondition: strictly increasing.
 */
export function replayPlaybackTimes(rec: ReplayRecording, hz: number): number[] {
  if (typeof hz !== 'number' || !Number.isFinite(hz) || hz <= 0 || hz > MAX_PLAYBACK_HZ) {
    throw new Error(`hz must be finite and in (0, ${MAX_PLAYBACK_HZ}], got ${hz}`);
  }
  const t0 = rec.frames[0].t_s;
  const tEnd = rec.frames[rec.frames.length - 1].t_s;
  const times = new Set<number>([rec.impact_t_s, tEnd]);
  for (let k = 0; t0 + k / hz < tEnd; k += 1) times.add(t0 + k / hz);
  return [...times].sort((a, b) => a - b);
}

/** World Z-up transform as a Three.js Y-up position and quaternion. */
export function replayTransformToThree(tr: ReplayTransform): { position: THREE.Vector3; quaternion: THREE.Quaternion } {
  const [w, x, y, z] = tr.quaternion_wxyz;
  // (x, y, z) -> (x, z, -y) is a proper rotation, so the quaternion's vector
  // part maps like any other vector and w is unchanged.
  const v = zUpToThreeYUp([x, y, z]);
  return { position: zUpToThreeYUp(tr.position_m), quaternion: new THREE.Quaternion(v.x, v.y, v.z, w) };
}
