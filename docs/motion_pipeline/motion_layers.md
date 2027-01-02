# Motion Layers

Motion layers replay a fitted swing on two clocks: the pivot (legs, pelvis, trunk
and head) at one time and the shoulder girdles, arms and club at another. The
result is a **kinematic replay**, not a dynamic simulation.

## Cut and Constraints

The fitted MuJoCo golfer was inspected before the cut was chosen:

- The club is not a free body. It is a child of the lead forearm through the two
  lead-wrist hinges, and the four flexible shaft links follow it.
- One `native_grip` site weld ties the trail hand to the club.
- Both shoulder girdles and the head attach to the thorax body (`COMRod`) only.
- Three joint equalities couple thoracic to lumbar rotation. A lumbar cut between
  those joints is therefore refused too.

So the thorax is a clean cut: both ends of the grip weld are distal. The rule in
`split_at` is constraint closure: a cut crossed by a weld, equality or explicit
contact pair raises `CutError`. That refuses a shoulder, elbow or wrist cut.
Contacts that only collision masks allow are not attachments and are not checked.

## Method

Pivot coordinates are read at `tau_p` and distal coordinates at `tau_d`, then
forward kinematics runs. Between frames, scalar joint coordinates are linear in
time (rad, m, s; world Z up). `recompose_poses` gives the same result from poses,
`H(tau_p) inv(H(tau_d)) G(tau_d)` with `H` the thorax pose. It is the independent
check, and the only route for a free (`carried`) club.

## Named Golfer Cuts in Python

`MotionLayerReplay.build_golfer` uses the v2 golfer's coordinate names and the
rig's complete coordinate order. It reads the actual constraint graph from
`rig.tree()`. The default thorax split keeps the head with the pivot. A
`lumbar` split moves the thorax, head and arms together only on an uncoupled
tree. On the coupled golfer, `CutError.crossings` lists all three joint
equalities. Each entry includes the constraint's name, kind and two bodies.

```python
from src.shared.python.motion_layers import MotionLayerReplay, ThoraxHold

# Use a moving pivot clock to retain chest turn. The point is local to the chest.
held = MotionLayerReplay.build_golfer(
    swing, frames, rig, cut="thorax",
    hold=ThoraxHold(freeze_s=top_s, origin_local_m=(0.0, 0.0, 0.0)),
)
released = MotionLayerReplay.build_golfer(
    swing, frames, rig, cut="left_elbow", release_grip=True,
)
label = released.grip_line(0)
```

For local point `a` in metres, let `p = R a + t` using the world pose of the
thorax. Add `p(freeze_s) - p(frame)` to the three world translation coordinates
after two-clock recomposition. This shifts the entire golfer, including the feet.
Forward kinematics must reproduce that translation alone on every moving body
and leave the rest fixed (absolute tolerance `1e-10` per matrix entry).
An explicit attachment to the world or a possible root joint coupling blocks
the hold. The replay stores the point, freeze time and world target.

Use `left_` or `right_` with `shoulder`, `elbow` or `wrist` to move just that
joint and its descendants. Both wrist branches must identify the single
`native_grip` weld. Only `release_grip=True` allows it to cross, and every other
crossing still blocks the cut. The flagged v1 record identifies the released
weld. `grip_line(i)` labels every released frame, including zero separation.
`grip_residual_m[i]` measures the distance between the weld sites in metres.
No IK runs. This gap measures position only and cannot certify orientation,
contact, forces or dynamic feasibility.

Run `python3 -m pytest -m unit tests/unit/motion_layers` for the synthetic checks.

## Evidence

On a private fitted 7-iron swing (657 frames, 359 Hz):

| Check                                                | Result                     |
| ---------------------------------------------------- | -------------------------- |
| Joint route against the pose route, five clock pairs | 1.1e-15 largest difference |
| Grip residual change at source frames                | 5.8e-16 m                  |
| Largest source grip residual                         | 4.69 mm                    |
| Largest residual halfway between frames              | 4.70 mm                    |

The 5 mm grip limit therefore passes this swing. Frames above it are flagged in
the video and the manifest.

## Use

```bash
python -m src.tools.native_viewer_export.motion_layers BUNDLE.npz OUT.mp4 \
  --freeze top --ball X Y Z --impact SECONDS
```

`--freeze` names the event that holds a layer: address, top, transition, delta,
impact or finish. `--scene` takes a prebuilt MJCF when the default club drawing
does not fit the bundle's shaft. `OUT.npz` is the `motion-layers/v1` record. It
carries `recording_sha256`, the SHA-256 of the source recording's coordinate
order, clock and joint coordinates (little-endian f64, as in
`InputBundle.target_sha256`).

## Recording Identity

`MotionLayerReplay.load(path, capture=swing)` opens a record against a capture.
It refuses a record built from a different capture, even one with the same
length or duration. A record written before the field existed still opens on
its own, but is refused when opened against a capture because its identity
cannot be confirmed. Two captures with identical coordinate order, clock and
coordinates share an identity: the replay cannot tell them apart.

## Limits

- Arms-only motion includes the shoulder girdle. It is not an arm contribution,
  and no percentage or speed share follows from it.
- `InputBundle` refuses a record flagged `kinematic_replay`, so the dynamics and
  attribution tools that load bundles refuse it. Code handed bare arrays cannot
  tell. The recording identity binds a record to the capture it was built from,
  not to a file name or a person.
- The ground and ball lines report the clubhead only. Without geometry they read
  "not checked", as body intersections always do. No pose is corrected.
