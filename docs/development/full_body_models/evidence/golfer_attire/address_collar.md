# Collar at Address

The two sheets show the upright front, address front and address three-quarter
views from left to right. The camera follows the head's heading. The reference
driver uses skinned hands, the CC0 body and its standard polo trim.

## Default Profile

![Default Collar at Rest and at Address](default_collar.png)

## Showpiece Profile

![Showpiece Collar at Rest and at Address](showpiece_collar.png)

## Measurements

| Profile | Rim Vertices | Neck Lead at Address (mm) | Upright Gap (mm) | Address Gap (mm) |
| --- | ---: | ---: | ---: | ---: |
| Default | 88 | 1.483 | 0 | 0 |
| Showpiece | 88 | 2.017 | 0 | 0 |

MuJoCo 3.8.0 evaluated the current driver reference at reset and at
`tests/fixtures/model_appearance/address_pose.json`. The latter sets joint
angles in radians and translations in metres by joint name. These synthetic
poses check appearance only. They establish neither grip closure nor dynamics.

The probe identifies the shirt's neck loop at reset and follows those same
vertices in the native scenes. In the head frame, +x points forward and +z
points up. Subtract the frontmost rim x from the largest skin x within
10 mm of that rim height, within 50 mm of the midplane and less than
60 mm behind that rim point. This uses the sampling window of the forward
bend probe in `test_body_skin_dress.py`. The window and camera angles
(azimuth and elevation in degrees, distance in metres) are in
[address_collar.json](address_collar.json).

The gap is the maximum distance from a rim vertex to its nearest skin vertex.
The limits in `assets/body_skin_cc0/dress_settings.json` allow 5 mm of
neck lead and a 1 mm change in gap. Both profiles pass. Coincident vertices
do not rule out exposed skin between the shirt and the separate collar trim.
A thin strip shows beside the trim in the default three-quarter view. The
upright edge looks nearly flat on showpiece. The owner's address score of at
least 4/5 for both views remains pending on #15295.

## Reproduction

Run from the repository root with the native MuJoCo and Pillow dependencies.
The command replaces the two sheets and prints the unrounded measurements.

```sh
MUJOCO_GL=egl python3 -m docs.development.full_body_models.evidence.golfer_attire.render_address_collar
```
