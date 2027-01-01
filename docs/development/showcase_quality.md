# Fitted Swing Render Admission

## Scope

Use one serial build directory per golfer. Pin one motion bundle per club.
A fitted shaft is part of the kinematic match. Reintegrating it under a
prescribed grip discards that match and adds a different experiment. The
driver comparison must use the same input as the other driver views.
Never infer effort, collision response or forward-dynamics accuracy from
a replay. An alternate flex needs independent evidence.

## Export Contract

1. Load the validated input bundle. Pass its decoded spec, reference
   positions, club name and scalar model joint order to
   `scripts.showcase_frames.quality.fitted_track`. Preserve the native clock,
   event indices, length and all shaft coordinates. Reject a rigid demo,
   placeholder shaft or ambiguous coordinate map.
2. Evaluate FK at **every native sample**, including follow-through.
   For the straight reference only, zero shaft coordinates at the same
   body pose. Store the magnitude of relative head rotation in degrees
   and the Euclidean change in face-centre position in metres. For
   torsion-free chains the rotation magnitude conservatively includes
   rotation from composing successive bends.
3. Build `SwingEvidence` in the rendered Z-up course frame. Use the
   spine-local hub-to-shoulder vectors at address. Protraction is
   atan2(anterior, outward) and elevation is atan2(superior, horizontal
   length). Mirror the lateral axis for the right side. These are model
   proxies. Do not read a screen-space shrug as a joint angle.
4. Check `check_swing` before export. Call `seal_timeline(work, key, club, bundle, evidence)`
   after writing the static scene, mesh and timeline. Call `record_source`
   for each downstream clip against the same package registry. Use
   `admit_timeline` before any direct launch. The frame launcher does
   this for timelines declaring motion or containing a ball. Older
   ball jobs require a fresh export in an empty directory. Keep source
   paths, manifests and evidence private. A digest proves file identity,
   not the accuracy of submitted FK.

Both sealing and admission decode the source using the shared
`InputBundle.load` validator, then enforce `fitted_track` against that bundle's
own coordinate order. A valid digest cannot admit an unsupported schema, rigid
shaft, empty bend track, wrong club, missing provenance or declared demo. The
bundle's native sample count and time step must match the submitted evidence.
Provenance labels and populated coordinates are screening evidence, not proof
that a real capture was fitted or that the submitted FK is accurate.

Club names are case-insensitive and trimmed. `iron`, `7-iron` and `iron7` share
the canonical `iron7` identity; `driver` is the other supported club. Unknown
names are rejected before placement checks or registry writes. New timelines
and registry keys use canonical names. Re-export older packages whose registry
contains alias keys; they are rejected rather than silently sharing two inputs.
Admission runs on the original assets before the deforming-tube staging from
#18278, preserving both source screening and continuous-shaft replay.

## Screening Limits and References

- Require bilateral forward protraction up to 45° and elevation within
  ±15°. These are screening assumptions relative to model neutral.
  [Ludewig et al.](https://pubmed.ncbi.nlm.nih.gov/15089027/) report
  11–15° maximum clavicular elevation during arm elevation.
  [Isolated protraction, Fig. 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC9937811/)
  motivates the direction. Neither study establishes a golf address norm.
- [MacKenzie and Sprigings, 2009, pp. 13–16](https://sashomackenzie.com/publications/MacKenzie%202009%20Understanding%20the%20role%20of%20shaft%20stiffness%20in%20the%20golf%20swing.pdf)
  describe measured lag up to 7 cm and toe-up over 15 cm. Use 18 cm as
  a conservative review trigger and apply the existing shaft-fit 20°
  slope budget to total rotation. These are engineering limits applied
  throughout replay, including unvalidated post-impact motion.
  Table 1 gives 625, 194 and 148 N m/rad for a stiff three-spring model
  fitted under a 1 kg load with a 30 cm clamp. Compare compliance under
  identical boundary conditions before changing EI. Substituting these
  constants into four midpoint joints or copying the paper's fitted
  damping would change the model without calibration.
- Use the norm of the second grip difference divided by the squared
  sample period. Flag above 800 m/s² or above both 250 m/s² and four
  times the 99th percentile. These heuristic spike checks neither filter
  the data nor establish physiological limits.
- Require an address head within 25 cm of the ball and above ground.
  Use a 35–55 mm driver tee or turf for irons. Compare the ball centre
  with the candidate surface point plus one radius along the outward
  face normal within 10 mm. A failed contact check blocks final output.
  Missing ball observations must be disclosed as assumed geometry.

## Reproduction

Run `python -m pytest tests/unit/scripts/test_showcase_quality.py tests/unit/scripts/test_showcase_frames.py`.
Synthetic fixtures test failure paths and unchanged coordinate replay.
For a rejected passive response, halve the integration step, vary damping,
and isolate forcing before and after contact. Omitting the impact impulse
precludes physical validation of the resulting recoil.
