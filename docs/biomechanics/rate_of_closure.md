# Rate-of-Closure Measures

Source: Phillip J. Cheetham, _The Relationship of Club Handle Twist Velocity to
Selected Biomechanical Characteristics of the Golf Drive_, PhD dissertation,
Arizona State University, June 2014
([ASU KEEP record](https://keep.lib.asu.edu/items/152912)). Page numbers are the
printed ones. The dissertation numbers no equations.

Code: `src/shared/python/biomechanics/rate_of_closure.py`.

## Definitions as Transcribed

| Measure                         | Source definition                                                                                                                                                                                                                                                                                               | Citation                           |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| Handle Twist Velocity (HTV)     | "the angular velocity of the club handle around its long axis": the global angular velocity of the handle frame, resolved into that frame, long-axis component. The frame has its origin at mid-hands, one axis along the shaft and one in line with the heel. The TPI database calls it handle axial velocity. | Chapter 2, p. 11; p. 4             |
| Swing Plane Velocity (SPV)      | Angular velocity "in the swing plane, that is, its angular velocity around a normal to the swing plane".                                                                                                                                                                                                        | Chapter 1, p. 2; Appendix A, p. 66 |
| Clubhead Closing Velocity (CCV) | "the angular velocity about a local vertical axis through the center of gravity of the head".                                                                                                                                                                                                                   | Appendix A, p. 66; also p. 2       |
| Relation                        | `CCV = HTV sin(θ) + SPV cos(θ)`, with θ the lie angle of the driver.                                                                                                                                                                                                                                            | p. 13, Figure 8; p. 67, Figure 25  |
| Twist Release Point             | The point at which HTV turns from opening to closing ("goes positive").                                                                                                                                                                                                                                         | Chapter 4, p. 33, Figure 17        |
| Impact Sample                   | The sample before the clubhead returns to its address horizontal position, checked against the drop in clubhead speed.                                                                                                                                                                                          | Chapter 2, p. 10, Figure 5         |

Closing is positive.

## Differences Between the Measures

- HTV is about the shaft, SPV about the swing plane normal and CCV about the
  vertical. They are three projections of angular velocity, not three names.
- CCV equals the Figure 8 relation only when the angular velocity has no part
  outside the shaft and the in-plane normal that lies in the vertical plane of
  the shaft. A fitted plane that is turned out of that position, or pitch
  rotation, makes `closing_rad_s` and `figure_8_closing_rad_s` differ.
- A vertical shaft gives CCV = HTV (like putting); a horizontal shaft gives
  CCV = SPV (like batting) (p. 13).
- CCV is larger than HTV at impact in the data the dissertation quotes (p. 12).

## Choices Made Here, Not Defined in the Source

- **CCV axis:** the world vertical. Figure 8 draws it vertical.
- **θ:** the shaft elevation at each sample, not a catalogue lie angle.
- **Swing plane:** the dissertation gives no fit. Callers pass a fitted plane,
  for example `conventions.fit_functional_swing_plane`.
- **Release crossing:** the last one at or before impact; unknown when missing
  samples could hide a later one.
- **Impact Sample:** the source's check against the drop in clubhead speed is
  not applied.
- **Capture axes:** an RW3 capture is taken to be Z up. The file does not say
  and the reader does not check it.
- **Rigid club:** shaft twist is not added (p. 13).

## Not Found in the Source

- A face-angle rate per unit of club travel (degrees per metre).
- A rate of closure measured in the swing plane or about the clubhead path.
- A filter, sampling rate or differentiation method for HTV.
- A calculation of SPV or CCV. The database studies report HTV only.

The HTV to CCV ratio of 0.62 (p. 11) is a personal communication from another
study. It is not used as a constant or a check.

## Using the Measures

- **Captures:** `rate_of_closure_inputs.read_rw3_club` reads the RW3 Club
  sensor and its digitized shaft; `address_return_time` gives the Impact Sample.
  C3D files carry no handle orientation and are not read. The clubhead path is
  the digitized far end of the shaft.
- **Report package and viewer (captures):**

  ```bash
  python3 -m src.tools.swing_report_package --rw3 swing.rw3 --out package \
    --handedness right --plane-window START END --target-direction 1 0
  ```

  This writes `report_data/` (channels, impact metrics, Impact and Twist
  Release events) and `viewer.html` (the club with the `closure` layer).
- **API:** `POST /swing-report/rate-of-closure`. Captures send `club_rotations`;
  model output sends `club_quat_wxyz`. The report package build reads captures
  only.
