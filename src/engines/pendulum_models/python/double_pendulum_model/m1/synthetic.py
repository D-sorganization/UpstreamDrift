"""Reproducible articulated source with a passive second grip. Inertia unqualified."""

import numpy as np

from .reduction import BodyMap, Trajectory, extract

# The trail chain is displaced along the hinge axes. Its endpoint coincides
# with the shaft anchor throughout the prescribed trajectory.
_XML = """<mujoco model="synthetic M1 source">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.80665"/>
  <default><joint axis="0 -1 0"/></default>
  <worldbody>
    <body name="base" pos="0 0 1.5">
      <joint name="right" type="slide" axis="1 0 0"/>
      <joint name="up" type="slide" axis="0 0 1"/>
      <joint name="turn"/>
      <joint name="tilt" axis="1 0 0"/>
      <inertial mass="12" pos="0 0 0" diaginertia=".5 .5 .5"/>
      <site name="hub"/><site name="down" pos="0 0 -.1"/>
      <body name="upper">
        <joint name="shoulder"/>
        <inertial mass="2.5" pos="0 0 -.2" diaginertia=".04 .04 .005"/>
        <body name="fore" pos="0 0 -.4">
          <joint name="elbow"/>
          <inertial mass="1.5" pos="0 0 -.15" diaginertia=".02 .02 .003"/>
          <site name="wrist" pos="0 0 -.3"/>
          <body name="shaft" pos="0 0 -.3">
            <joint name="hinge"/>
            <inertial mass=".2" pos="0 0 -.5" diaginertia=".017 .017 .0001"/>
            <body name="distal" pos="0 0 -1">
              <inertial mass=".2" pos="0 0 0" diaginertia=".001 .001 .001"/>
              <site name="tip"/>
            </body>
          </body>
        </body>
      </body>
      <body name="trail" pos="0 .12 0">
        <joint name="trail_shoulder"/>
        <inertial mass="2" pos="0 0 -.2" diaginertia=".03 .03 .004"/>
        <body name="trail_fore" pos="0 0 -.4">
          <joint name="trail_elbow"/>
          <inertial mass="1" pos="0 0 -.15" diaginertia=".01 .01 .002"/>
        </body>
      </body>
    </body>
  </worldbody>
  <equality><connect body1="shaft" body2="trail_fore" anchor="0 0 0"/></equality>
</mujoco>"""


def example(*, planar: bool = False) -> tuple[Trajectory, BodyMap]:
    """Return nine analytic coordinates with SI derivatives over a 0.6 s arc."""
    time = np.linspace(0, 0.6, 13, dtype=np.float64)
    amplitude = np.array(
        [0.09, 0.04, 0.3, 0 if planar else 0.12, 1.1, 0.18, 0.7, 1.1, 0.18]
    )
    rate = np.array([4, 5, 3, 9, 4, 7, 6, 4, 7])
    phase = np.outer(time, rate) + [0, 0.3, -0.6, 0.4, -1.3, 0, -1.4, -1.3, 0]
    qpos = amplitude * np.sin(phase)
    source = Trajectory(
        xml=_XML,
        reference_qpos=np.zeros(9),
        time_s=time,
        qpos=qpos,
        qvel=rate * amplitude * np.cos(phase),
        qacc=-(rate**2) * qpos,
        units="SI",
        frame="world",
    )
    return source, BodyMap(
        sites=("hub", "down", "wrist", "tip"),
        lead=("upper", "fore"),
        club=("shaft", "distal"),
        excluded_trail=("trail", "trail_fore"),
    )


if __name__ == "__main__":
    import sys

    sys.stdout.write(extract(*example()).to_json())
