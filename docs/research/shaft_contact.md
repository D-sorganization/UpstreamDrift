# Parametric Shaft Contact

Pass a [HoselDelivery](../../src/shared/python/physics/shaft_contact.py)
to `SwingBallFlightPipeline.run` with a physical face normal and zero
loft override. Conventional calls retain the selected impact model.
The delivery takes a validated `ClubBuild` from
[club_build](../../src/shared/python/club_fitting/club_build.py).
The optional path takes world velocity at the seated shaft tip in m/s,
world angular velocity in rad/s, a world shaft rotation and the native
face centre in m. The schema does not specify face depth. Supply a
measured or explicitly synthetic face centre. The tests assume 35 mm.

## Frames and Calculation

Let b be the native inward bore unit axis, z the normalized cross product
of native +x with b and x = b × z. Clocking aligns the projected face
normal with shaft +x. Reject parallel geometry and improper rotations.
The native-to-world rotation R is the shaft triad times [x b z] transposed.
The seated tip is at bore entrance plus insertion depth times b.
Add angular velocity crossed with R(CG − tip) to the tip velocity.

Native +x is the face normal, +y heel and +z high. Rotate the lever
from CG to face centre plus (0, −toe, high) by R. Rotate the full CG
tensor as R I Rᵀ. Use the existing
[rigid contact solver](../../src/shared/python/physics/rigid_contact.py)
with head mass, restitution and Coulomb friction. This single impulse
sets launch velocity and spin together. The stationary ball gains
half its mass times speed squared plus half its inertia times angular
speed squared. Contact duration is zero in this instantaneous model.
No additional gear increment or loft rotation applies.

## Verification and Limits

Run `python -m pytest tests/unit/physics/test_shaft_contact.py`.
Synthetic ±14 mm strikes at 45 m/s with 12° physical loft must reverse
lateral launch and vertical-axis spin. The symmetric centred strike
has zero vertical-axis spin and greater speed. Check bore alignment,
tip translation, non-diagonal inertia sensitivity and proper rotation.
Flight is stubbed. The tests do not validate carry, measured club data,
face curvature, contact compliance or golfer adaptation.
