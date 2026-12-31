# Modern Polo Defaults

[Five Synthetic Poses in MuJoCo](modern_polo.png) · #17975

The top row shows the low navy collar and white edge. The next two rows
show the left and right sleeve bands. Both bands retain their blue colour
and closed shape. The shoulder hides most of the left cuff at the top and
partway down. Those two labelled panels isolate the posed cuff for inspection.
They cannot establish clearance between the arm and torso. Parts of the
white edge also disappear behind the raised shoulder.

## Poses and Measurements

Use the default skinned CC0 export from `_xml(None)` in
`tests/unit/motion_matching/test_mujoco_body_attire_17211.py`. Set joint
positions from `tests/fixtures/model_appearance/address_pose.json` and add
the corresponding deltas in `swing_poses.json`. Halfway down uses the mean
of the top and impact deltas with missing values set to zero. Run
`mj_forward` at each pose and centre the native camera on the collar and
then each cuff. These are static appearance checks with synthetic joints.

The table gives minimum signed distances in mm from collar and tip vertices to
the body skin and head shell, using the garment test's `_apart` method.

| Pose | Collar to Skin | Collar to Head | Tip to Skin |
| --- | ---: | ---: | ---: |
| Address | 3.04 | 22.87 | 7.43 |
| Top | 0.53 | 19.09 | 3.67 |
| Halfway Down | 2.20 | 21.31 | 6.32 |
| Impact | 3.04 | 22.87 | 7.43 |
| Finish | 3.05 | 22.66 | 7.21 |

With the requested 10 mm stand and the old 14 mm foot and 0.7 slope,
the collar entered the neck by 1.32 mm at the top. Moving the foot to
13 mm and reducing the inward slope to 0.3 cleared it. Using the sewn
edge's weights across each section of the 4 mm stripe kept both folding
and stretch within the existing swing limits. No mass, inertia, joint
mapping or contact parameters changed.
