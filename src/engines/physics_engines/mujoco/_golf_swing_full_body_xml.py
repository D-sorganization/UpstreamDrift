"""MJCF XML model definitions — extracted from golf_swing_models_xml.py.

Import via golf_swing_models_xml, not directly.
"""

from __future__ import annotations

from src.shared.python.core.constants import (
    DEFAULT_TIME_STEP,
    GOLF_BALL_MASS_KG,
    GOLF_BALL_RADIUS_M,
    GRAVITY_M_S2,
)

# Convert to float for use in f-strings.
# PhysicalConstant is a float subclass whose ``__repr__``/``__str__`` emits
# ``PhysicalConstant(9.807, unit='m/s^2')``, which corrupts MJCF attributes
# when interpolated directly. Cast to plain float once and interpolate the
# float so ``mujoco.MjModel.from_xml_string`` accepts the resulting XML.
_GRAVITY = float(GRAVITY_M_S2)
_BALL_MASS = float(GOLF_BALL_MASS_KG)
_BALL_RADIUS = float(GOLF_BALL_RADIUS_M)
_BALL_RADIUS_INNER = _BALL_RADIUS * 0.998
_TIME_STEP = float(DEFAULT_TIME_STEP)

FULL_BODY_GOLF_SWING_XML = rf"""
<mujoco model="golf_full_body_swing">
  <option timestep="0.002" gravity="0 0 -{_GRAVITY}" integrator="RK4"/>

  <compiler angle="radian" coordinate="local" inertiafromgeom="true"/>

  <visual>
    <global offwidth="1024" offheight="1024"/>
    <map znear="0.01" zfar="50"/>
    <headlight diffuse="0.8 0.8 0.8" ambient="0.3 0.3 0.3"/>
    <quality shadowsize="4096"/>
  </visual>

  <asset>
    <material name="torso_mat" rgba="0.7 0.5 0.4 1"/>
    <material name="arm_mat" rgba="0.6 0.4 0.3 1"/>
    <material name="leg_mat" rgba="0.5 0.5 0.6 1"/>
    <material name="club_mat" rgba="0.2 0.2 0.2 1"/>
    <material name="grip_mat" rgba="0.1 0.1 0.1 1"/>
    <material name="ground_mat" rgba="0.4 0.6 0.3 1"/>
  </asset>

  <worldbody>
    <!-- Ground plane -->
    <geom name="floor" type="plane" size="10 10 0.1" material="ground_mat"/>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>

    <!-- Camera views -->
    <camera name="side" pos="-5 -2 1.5" euler="0.15 0 0.35" mode="fixed"/>
    <camera name="front" pos="0 -5 1.5" euler="0.15 0 1.57" mode="fixed"/>
    <camera name="top" pos="0 0 6" euler="0 0 0" mode="fixed"/>
    <camera name="follow" pos="-3 -1 2" xyaxes="0 -1 0 1 0 2" mode="trackcom"/>

    <!-- Left foot (grounded) -->
    <body name="left_foot" pos="-0.15 0 0.05">
      <geom name="left_foot_geom" type="box" size="0.08 0.12 0.04"
            rgba="0.3 0.3 0.3 1" mass="1.0"/>

      <!-- Left ankle -->
      <body name="left_shin" pos="0 0 0.05">
        <joint name="left_ankle" type="hinge" axis="1 0 0"
               range="-0.8 0.8" damping="1.5"/>

        <!-- Left shin -->
        <geom name="left_shin_geom" type="capsule"
              fromto="0 0 0 0 0 0.43" size="0.04"
              material="leg_mat" mass="4.0"/>

        <!-- Left knee -->
        <body name="left_thigh" pos="0 0 0.43">
          <joint name="left_knee" type="hinge" axis="1 0 0"
                 range="-2.0 0" damping="2.0"/>

          <!-- Left thigh -->
          <geom name="left_thigh_geom" type="capsule"
                fromto="0 0 0 0 0 0.45" size="0.055"
                material="leg_mat" mass="8.0"/>

          <!-- Left hip connection point -->
          <site name="left_hip_site" pos="0 0 0.45"/>
        </body>
      </body>
    </body>

    <!-- Right foot (grounded) -->
    <body name="right_foot" pos="0.15 0 0.05">
      <geom name="right_foot_geom" type="box" size="0.08 0.12 0.04"
            rgba="0.3 0.3 0.3 1" mass="1.0"/>

      <!-- Right ankle -->
      <body name="right_shin" pos="0 0 0.05">
        <joint name="right_ankle" type="hinge" axis="1 0 0"
               range="-0.8 0.8" damping="1.5"/>

        <!-- Right shin -->
        <geom name="right_shin_geom" type="capsule"
              fromto="0 0 0 0 0 0.43" size="0.04"
              material="leg_mat" mass="4.0"/>

        <!-- Right knee -->
        <body name="right_thigh" pos="0 0 0.43">
          <joint name="right_knee" type="hinge" axis="1 0 0"
                 range="-2.0 0" damping="2.0"/>

          <!-- Right thigh -->
          <geom name="right_thigh_geom" type="capsule"
                fromto="0 0 0 0 0 0.45" size="0.055"
                material="leg_mat" mass="8.0"/>

          <!-- Right hip connection point -->
          <site name="right_hip_site" pos="0 0 0.45"/>
        </body>
      </body>
    </body>

    <!-- Pelvis (connected to both legs via equality constraints) -->
    <body name="pelvis" pos="0 0 0.93">
      <freejoint/>
      <geom name="pelvis_geom" type="box" size="0.16 0.09 0.09"
            rgba="0.6 0.5 0.4 1" mass="12"/>

      <!-- Torso connected via spine joints -->
      <body name="lower_torso" pos="0 0 0.1">
        <joint name="spine_bend" type="hinge" axis="1 0 0"
               range="-0.5 0.8" damping="3.0"/>

        <geom name="lower_torso_geom" type="capsule"
              fromto="0 0 0 0 0 0.25" size="0.12"
              material="torso_mat" mass="12"/>

        <body name="upper_torso" pos="0 0 0.25">
          <joint name="spine_rotation" type="hinge" axis="0 0 1"
                 range="-1.8 1.8" damping="3.0"/>

          <geom name="upper_torso_geom" type="capsule"
                fromto="0 0 0 0 0 0.25" size="0.14"
                material="torso_mat" mass="15"/>

          <!-- Head (for reference) -->
          <body name="head" pos="0 0 0.30">
            <geom name="head_geom" type="sphere" size="0.1"
                  rgba="0.9 0.7 0.6 1" mass="5"/>
          </body>

          <!-- Left shoulder -->
          <body name="left_shoulder" pos="-0.20 0 0.20">
            <joint name="left_shoulder_swing" type="hinge" axis="0 1 0"
                   range="-2.2 3.0" damping="1.5"/>
            <joint name="left_shoulder_lift" type="hinge" axis="1 0 0"
                   range="-1.5 1.5" damping="1.5"/>

            <geom name="left_upper_arm" type="capsule"
                  fromto="0 0 0 0.28 0 -0.06" size="0.035"
                  material="arm_mat" mass="2.5"/>

            <body name="left_elbow" pos="0.28 0 -0.06">
              <joint name="left_elbow" type="hinge" axis="0 1 0"
                     range="-2.5 0" damping="1.0"/>

              <geom name="left_forearm" type="capsule"
                    fromto="0 0 0 0.26 0 0" size="0.03"
                    material="arm_mat" mass="1.5"/>

              <body name="left_hand" pos="0.26 0 0">
                <joint name="left_wrist" type="hinge" axis="0 1 0"
                       range="-1.6 1.6" damping="0.5"/>
                <geom name="left_hand_geom" type="box"
                      size="0.04 0.02 0.09"
                      rgba="0.9 0.7 0.6 1" mass="0.4"/>
              </body>
            </body>
          </body>

          <!-- Right shoulder -->
          <body name="right_shoulder" pos="0.20 0 0.20">
            <joint name="right_shoulder_swing" type="hinge" axis="0 1 0"
                   range="-3.0 2.2" damping="1.5"/>
            <joint name="right_shoulder_lift" type="hinge" axis="1 0 0"
                   range="-1.5 1.5" damping="1.5"/>

            <geom name="right_upper_arm" type="capsule"
                  fromto="0 0 0 0.28 0 -0.06" size="0.035"
                  material="arm_mat" mass="2.5"/>

            <body name="right_elbow" pos="0.28 0 -0.06">
              <joint name="right_elbow" type="hinge" axis="0 1 0"
                     range="-2.5 0" damping="1.0"/>

              <geom name="right_forearm" type="capsule"
                    fromto="0 0 0 0.26 0 0" size="0.03"
                    material="arm_mat" mass="1.5"/>

              <body name="right_hand" pos="0.26 0 0">
                <joint name="right_wrist" type="hinge" axis="0 1 0"
                       range="-1.6 1.6" damping="0.5"/>
                <geom name="right_hand_geom" type="box"
                      size="0.04 0.02 0.09"
                      rgba="0.9 0.7 0.6 1" mass="0.4"/>

                <!-- Club attached to right hand -->
                <body name="club" pos="0 0 -0.09" euler="0 -0.35 0">
                  <joint name="club_wrist" type="hinge" axis="0 1 0"
                         range="-1.2 1.2" damping="0.3"/>

                  <geom name="club_grip" type="capsule"
                        fromto="0 0 0 0 0 -0.28" size="0.015"
                        material="grip_mat" mass="0.1"/>

                  <geom name="club_shaft" type="capsule"
                        fromto="0 0 -0.28 0 0 -1.08" size="0.012"
                        material="club_mat" mass="0.28"/>

                  <body name="clubhead" pos="0 0 -1.08">
                    <geom name="clubhead_geom" type="box"
                          size="0.06 0.04 0.032"
                          rgba="0.15 0.15 0.15 1" mass="0.2"/>
                    <geom name="clubface" type="box"
                          size="0.061 0.041 0.005"
                          pos="0 0.041 0"
                          rgba="0.9 0.2 0.2 0.7"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Golf ball -->
    <body name="ball" pos="0 0.15 0.02135">
      <freejoint/>
      <geom name="ball_geom" type="sphere" size="{_BALL_RADIUS}"
            rgba="1 1 1 1" mass="{_BALL_MASS}"
            condim="3" friction="0.8 0.005 0.0001"/>
    </body>
  </worldbody>

  <!-- Connect pelvis to legs -->
  <equality>
    <connect body1="pelvis" body2="left_thigh" anchor="0 0 0"/>
    <connect body1="pelvis" body2="right_thigh" anchor="0 0 0"/>
    <weld body1="left_hand" body2="club" relpose="0 0 -0.18 1 0 0 0"/>
  </equality>

  <actuator>
    <!-- gear="1" makes ctrl the joint torque in N.m, so ctrlrange is the
         physiological limit (#17073 UD-C-03). -->
    <!-- Legs -->
    <motor name="left_ankle_motor" joint="left_ankle" gear="1"
           ctrllimited="true" ctrlrange="-40 40"/>
    <motor name="left_knee_motor" joint="left_knee" gear="1"
           ctrllimited="true" ctrlrange="-120 120"/>
    <motor name="right_ankle_motor" joint="right_ankle" gear="1"
           ctrllimited="true" ctrlrange="-40 40"/>
    <motor name="right_knee_motor" joint="right_knee" gear="1"
           ctrllimited="true" ctrlrange="-120 120"/>

    <!-- Torso -->
    <motor name="spine_bend_motor" joint="spine_bend" gear="1"
           ctrllimited="true" ctrlrange="-100 100"/>
    <motor name="spine_rotation_motor" joint="spine_rotation" gear="1"
           ctrllimited="true" ctrlrange="-100 100"/>

    <!-- Left arm -->
    <motor name="left_shoulder_swing_motor" joint="left_shoulder_swing" gear="1"
           ctrllimited="true" ctrlrange="-80 80"/>
    <motor name="left_shoulder_lift_motor" joint="left_shoulder_lift" gear="1"
           ctrllimited="true" ctrlrange="-80 80"/>
    <motor name="left_elbow_motor" joint="left_elbow" gear="1"
           ctrllimited="true" ctrlrange="-60 60"/>
    <motor name="left_wrist_motor" joint="left_wrist" gear="1"
           ctrllimited="true" ctrlrange="-30 30"/>

    <!-- Right arm -->
    <motor name="right_shoulder_swing_motor" joint="right_shoulder_swing" gear="1"
           ctrllimited="true" ctrlrange="-80 80"/>
    <motor name="right_shoulder_lift_motor" joint="right_shoulder_lift" gear="1"
           ctrllimited="true" ctrlrange="-80 80"/>
    <motor name="right_elbow_motor" joint="right_elbow" gear="1"
           ctrllimited="true" ctrlrange="-60 60"/>
    <motor name="right_wrist_motor" joint="right_wrist" gear="1"
           ctrllimited="true" ctrlrange="-30 30"/>

    <!-- Club -->
    <motor name="club_wrist_motor" joint="club_wrist" gear="1"
           ctrllimited="true" ctrlrange="-20 20"/>
  </actuator>
</mujoco>
"""
