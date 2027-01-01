# Palm Fold and Lead Thumb Contact

**No pose passes every bound.** In the shipped grip, the trail palm covers
half the exposed thumb at only 5 of 15 stations. The trial pads reach 9
stations but move almost twice as far from the bones as allowed. Keep the
existing settings and the expected failure for #15270.

## Score Table

The rows follow the [stills](palm_on_thumb_stills.png) and
[sections](palm_on_thumb_sections.png) from top to bottom. The lead hand is
red, the trail hand blue and the grip black. Bold values fail a bound.

| Pose | Median Wrap ≥ 50% | Mean Wrap | Stations ≥ 50% | Skin Shift ≤ 8 mm | Overlap ≤ 1 mm | Worst Crown Gap ≤ 2.5 mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fold Off | **22.9%** | 21.5% | 0/15 | **8.99 mm** | 0.00 mm | 1.4 mm |
| Shipped Fold | **25.0%** | 28.9% | 5/15 | 7.48 mm | 0.00 mm | 1.4 mm |
| Fold Off With Trial Pads | 61.1% | 54.2% | 9/15 | **15.99 mm** | 0.79 mm | 1.1 mm |

The fold raises mean wrap by 7.32 percentage points, above the required
2 points. In all four views the contact strip is mostly hidden. The axial
cuts at +25 and +40 mm show the blue palm descending around the red thumb.
The longitudinal cut shows why the crown can be close even when the flanks
remain exposed. The first three wrap stations still have zero coverage with
the fold on. Extending the skin search and pad reach to 20/18 mm and
32/30 mm respectively, with the same 6 mm pad travel cap, left median wrap
at 25.0% in both trials.

## Method and Reproduction

The grip frame has its origin at the lead station and positive z toward the
clubhead. Section coordinates are in mm. Each 5 mm station scores the share
of outward-facing lead thumb vertices within 1.5 mm of the trail skin.
The wrap score is the median of these shares. Crown gaps use the nearest
vertex per station with outward normal component at least 0.85 and at least
two such vertices. The table shows rounded values. The receipt checks wrap,
station count, skin shift and overlap at full precision.

The owner grip and three poses use `skinned_human_hand.json` and
`hand_visual_quality.json` in `scripts/config`. Only the fold limit changes
between the first two rows. The third uses `thumb_wrap_trial_pad` on the
unfolded hand. [View settings](palm_on_thumb_views.json) control the common
scale and the four angles measured around the shaft from the top of the grip.
These static meshes give no evidence of grip forces or forward dynamics.
The eight-view owner review remains outstanding.

Run from the repository root with the model dependencies installed.
The command rewrites both sheets and prints the per-station data and verdicts.

```bash
PYTHONPATH=. MPLBACKEND=Agg python3 docs/development/full_body_models/evidence/palm_on_thumb/render_palm_on_thumb.py
python3 -m pytest -m slow tests/unit/model_appearance/hand_backends/test_palm_fold_evidence_15270.py
```
