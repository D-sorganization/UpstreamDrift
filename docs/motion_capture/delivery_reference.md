# Read a Delivery Beside Impact Explorer

Use **Open in Impact Explorer** on an available Impact Parameters card.
The delivery reference stays available even if the optional simulator
bundle has not been built. Hide it to give the simulator more space.
Direct visits to Impact Explorer still open the original product.

## Compare Directions

- In the overhead view the target is up. The circle marks the direction
  of face-center travel. The square marks the face normal. Line lengths
  distinguish them and have no speed meaning.
- In elevation the target is to the right. Attack angle and dynamic loft
  are elevations of the two directions. The three-dimensional spin loft
  comes from the card. It can differ from the vertical separation.
- Check the source event. Peak clubhead speed can occur away from contact.
  A dash means the reference cannot display the corresponding value.
- Use **Aim shift** to turn the comparison line left or right by up to
  10 degrees. The step is half a degree. The underlying swing stays fixed.
  The face-to-path angle, attack, loft and speed remain unchanged.
  **Reset aim** restores the original alignment.

## Handedness and Manual Entry

The source signs follow the [impact parameters convention](../../src/shared/python/impact_parameters/__init__.py).
Positive club path means in-to-out. In the overhead view and the manual
controls, positive means right of target for either golfer. A left-handed
source path of +4° therefore reads 4° left. Shifting the comparison line
3° right changes that reading to 7° left. Without a known hand, lateral
guidance is withheld.

The target heading is measured counterclockwise from world −Y. Aim shift
is relative to the target and positive to the right. In Simulation, check
the reference point before copying the Manual Club Path or Manual Attack
Angle into Manual Constant-Twist Delivery. The provider accepts values
from −89° to +89°. The reference does not change provider settings, infer
shaft lean or predict ball flight.

The versioned link carries selected numeric readings rounded to three
decimal places and the source convention. Anyone receiving it can see
or edit those values. Review the original card for provenance.
