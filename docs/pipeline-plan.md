# Shape-Drawing Pipeline — 6-Stage Plan

Approved 2026-12-09. This is the signal-processing roadmap that bridges the two
course mini-projects into the final assignment: turning raw IMU samples into the
fixed-resolution image consumed by the PL CNN/SNN accelerators.

## Project context

Draw a shape in the air with a 6-axis IMU and classify it on a PYNQ board.

Data flow:

```
IMU -> PL (capture -> BRAM) -> PS reads BRAM
host sends rasterized image over UART -> PS pushes it to PL via AXI HP
PL accelerator (CNN / SNN) classifies, exposes result in control registers
PS polls the registers and reports the class to the host over UART
```

The two mini-projects this builds on:

1. PL hardware that reads IMU data and stores it in BRAM.
2. PL-side CNN and SNN accelerators that take an image (delivered via AXI HP by
   the PS), classify it, and expose the result through control registers.

The gap between raw IMU capture and image classification is closed by the stages
below. They run on the PS/host side between data acquisition and the accelerator
input.

## Stages

1. **Sensor calibration and static trimming** — calibrate IMU bias/scale and trim
   static (at-rest) readings.
2. **Low-pass filtering and orientation estimation** — filter raw data and
   estimate device orientation.
3. **Gravity removal and body-to-world frame transformation** — subtract gravity,
   rotate accelerations into the world frame.
4. **Integration to velocity and position** — double-integrate acceleration, with
   explicit drift mitigation.
5. **3D-to-2D projection** — fit the motion plane and project the 3D trajectory
   onto it.
6. **Normalization and rasterization** — normalize the 2D trajectory and rasterize
   it to a fixed-resolution image (the input expected by the CNN/SNN
   accelerators).

Each stage addresses a specific physical/algorithmic gap between raw IMU samples
and the fixed-resolution image the hardware accelerators consume. Keep later
stages' interface requirements (fixed image resolution, plane orientation, frame
conventions) in mind when designing earlier stages.

## Implementation status

| Stage | Scripts | Status |
|---|---|---|
| 1. Calibration | `scripts/imu_calibration.py` | exists (gyro-bias block currently disabled; accel bias from flat/flipped means) |
| 2. Filtering + orientation | `scripts/lib_filter.py`, `scripts/lib_attitude.py`, `scripts/sensor_filter_demo.py`, `scripts/attitude_ekf_demo.py` | implemented and verified (2026-12-09); see [attitude-ekf-plan.md](attitude-ekf-plan.md) |
| 3. Gravity removal + body→world | — | pending |
| 4. Integration to position | — | pending |
| 5. Plane fit + 3D→2D projection | — | pending |
| 6. Normalization + rasterization | — | pending |

Stage-2 decisions worth carrying forward: error-state EKF on quaternion + gyro
bias with a bias on/off toggle; gravity-only aiding leaves yaw (and the bias
along gravity) unobservable; the attitude rows of the Kalman gain are projected
onto the plane orthogonal to measured gravity so horizontal acceleration cannot
spiral the yaw estimate.
