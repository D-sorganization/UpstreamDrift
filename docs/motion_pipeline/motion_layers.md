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
