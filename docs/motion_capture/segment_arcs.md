# Draw Rotating Segments Along Short Arcs

Open a local 3D swing clip. In the orbit scene, choose **Smooth Motion**
and then **Segment Arcs**. Try 0.1× speed. Switch the option off to return
to linear motion. Reduced motion keeps playback on recorded frames.

## What Changes on Screen

Suppose a shaft rotates by 90° between two samples with a stationary grip.
Joining the endpoints by straight lines gives a midpoint with about 71%
of the original length. The arc option draws that midpoint at 45° with
the observed shaft length.

The display interpolates each root linearly. For every link, it rotates
the parent-to-child direction through the shorter arc and blends the two
observed lengths. It builds the pose from each root outward. A changing
marker distance therefore stays a changing distance.

When a link collapses or its directions are nearly opposite, the samples
cannot identify a reliable rotation plane. That link uses a linear offset
from its displayed parent. A badge shows the number of fallback links.
An unconnected marker follows its original straight path.

## What a Coach Can Infer

This is one possible path between measurements. The endpoints alone do
not reveal actual angular velocity, rotation about a shaft, contact or
motion exceeding half a turn between samples. A marker tree can also
contain connections that do not represent physical segments. Leave the
option off for those recordings.

Pause or step to inspect recorded coordinates. The table follows the
preceding sample during playback. Interpolation never changes the input,
event clock, review interval or recorded measurements.
