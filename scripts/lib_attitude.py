"""Attitude estimation: quaternion maths, error-state EKF, IMU simulator.

Conventions (must stay consistent across pipeline stages):

* Quaternion ``q = [w, x, y, z]``, Hamilton, unit norm, mapping
  **body -> world**: ``v_world = R(q) @ v_body``.
* World is Z up.  The accelerometer measures specific force in g; at
  rest ``f_body = R(q).T @ [0, 0, 1]`` (so a flat sensor reads +1 g on
  its own Z axis).
* Gyro bias is additive and subtracted: ``omega = radians(gyro_dps) - b``.
  The filter keeps ``b`` in rad/s; public values are in deg/s.
* Error state is a body-frame right perturbation:
  ``q_true = q_hat (x) exp(dtheta/2)``, ``b_true = b_hat + db``.
  ``P`` is 6x6 over ``[dtheta, db]``.

With the accelerometer Jacobian ``H = +[h]x`` for residual
``r = a_hat - h(q_hat)`` (the perturbation belongs to the true state,
not to the predicted measurement) and the transition
``F = [[I - [w]x dt, -I dt], [0, I]]`` the filter is self-consistent.

Gravity-only aiding cannot observe rotation about the measured gravity
direction, so the attitude rows of the Kalman gain are projected onto
the plane orthogonal to ``h`` (observability-constrained update).  Yaw is
then pure gyro integration; without this, horizontal acceleration leaks
into yaw through tiny yaw/tilt cross-covariances.

``AttitudeSimSource`` emits frames in the firmware format and exposes
ground truth, so the demo can report actual attitude error.
"""

import math
import struct
import time
from dataclasses import dataclass

import numpy as np

from lib_imu import FRAME, START1, START2

Z_AXIS = np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------------------
# Quaternion utilities
# ---------------------------------------------------------------------------

def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_normalize(q):
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return np.asarray(q, dtype=float) / n


def quat_exp(v):
    """Rotation vector -> quaternion."""
    th = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if th < 1e-9:
        return np.array([1.0, 0.5 * v[0], 0.5 * v[1], 0.5 * v[2]])
    s = math.sin(0.5 * th) / th
    return np.array([math.cos(0.5 * th), s * v[0], s * v[1], s * v[2]])


def quat_log(q):
    """Quaternion -> rotation vector (shortest arc)."""
    q = np.asarray(q, dtype=float)
    if q[0] < 0.0:
        q = -q
    v = q[1:]
    n = np.linalg.norm(v)
    if n < 1e-12:
        return 2.0 * v
    ang = 2.0 * math.atan2(n, q[0])
    return v * (ang / n)


def quat_to_rotmat(q):
    w, x, y, z = q
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ])


def quat_from_euler_zyx(roll, pitch, yaw):
    """ZYX Tait-Bryan angles in radians -> quaternion."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def euler_zyx_from_quat(q):
    """Quaternion -> (roll, pitch, yaw) in radians, ZYX, no unwrapping."""
    w, x, y, z = q
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def quat_angle_error_deg(q_a, q_b):
    """Angle between two attitudes in degrees, sign-invariant."""
    d = abs(float(np.dot(q_a, q_b)))
    return math.degrees(2.0 * math.acos(max(0.0, min(1.0, d))))


def _wrap_pi(a):
    """Wrap an angle in radians to (-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def euler_zyx_continuous(euler, ref):
    """Euler ZYX angles (rad) on the branch continuous with ``ref``.

    ``euler_zyx_from_quat`` is unique only for yaw/roll in (-pi, pi] and
    pitch in [-pi/2, pi/2].  The same attitude also has the equivalent
    representation ``(roll + pi, pi - pitch, yaw + pi)``, and every angle
    may be shifted by a multiple of 2*pi.  Plotting the raw extraction of
    a smooth motion therefore shows 360-degree jumps when roll/yaw cross
    +-180 and 180-degree flips when pitch crosses +-90, even though the
    quaternion (and the 3D cube drawn from it) is continuous.

    Pick the equivalent representation closest to ``ref`` (the previously
    displayed angles).  The result reconstructs exactly the same rotation
    via ``quat_from_euler_zyx``, so the trace agrees with the cube while
    staying continuous.
    """
    roll, pitch, yaw = euler
    candidates = (
        (roll, pitch, yaw),
        (_wrap_pi(roll + math.pi), math.pi - pitch, _wrap_pi(yaw + math.pi)),
    )
    best = None
    best_d2 = math.inf
    for cand in candidates:
        # Unwrap each angle relative to the reference, then measure how
        # far this branch is from it.
        unwrapped = tuple(ref[i] + _wrap_pi(cand[i] - ref[i]) for i in range(3))
        d2 = sum((unwrapped[i] - ref[i]) ** 2 for i in range(3))
        if d2 < best_d2:
            best, best_d2 = unwrapped, d2
    return best


def skew(v):
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


# ---------------------------------------------------------------------------
# Error-state EKF
# ---------------------------------------------------------------------------

@dataclass
class EKFUpdate:
    used: bool
    reason: str             # "ok" | "inflated" | "rejected" | "low_norm" | ...
    mahalanobis: float
    inflate: float
    norm_dev: float


class AttitudeEKF:
    """Quaternion + gyro-bias error-state EKF (accel-only aiding).

    ``estimate_bias=False`` freezes the bias at its initialised value and
    keeps the bias block of the covariance at exactly zero, so the
    attitude solution is identical to a quaternion-only filter.
    """

    def __init__(self, estimate_bias=True,
                 gyro_noise_deg_sqrt_s=0.5,
                 bias_rw_dps_sqrt_s=0.02,
                 accel_noise_g=0.02,
                 accel_gate_tol_g=0.08,
                 accel_gate_gain=50.0,
                 accel_reject_chi2=16.0,
                 accel_norm_min=0.2,
                 accel_norm_max=3.0,
                 att_init_std_deg=5.0,
                 bias_init_std_dps=0.2,
                 max_dt=0.1,
                 debug_checks=False):
        self.estimate_bias = estimate_bias
        self.accel_gate_tol = accel_gate_tol_g
        self.accel_gate_gain = accel_gate_gain
        self.accel_reject_chi2 = accel_reject_chi2
        self.accel_norm_min = accel_norm_min
        self.accel_norm_max = accel_norm_max
        self.max_dt = max_dt
        self.debug_checks = debug_checks

        self._q_att = math.radians(gyro_noise_deg_sqrt_s) ** 2
        self._q_bias = math.radians(bias_rw_dps_sqrt_s) ** 2
        self._r_acc = accel_noise_g ** 2
        self._att_var = math.radians(att_init_std_deg) ** 2
        self._bias_var = math.radians(bias_init_std_dps) ** 2

        self.q = None
        self.b = np.zeros(3)
        self.P = np.zeros((6, 6))
        self.t = None
        self._last = EKFUpdate(False, "not_initialized", 0.0, 1.0, 0.0)

    # -- lifecycle ---------------------------------------------------------

    @property
    def initialized(self):
        return self.q is not None

    def initialize(self, q=(1.0, 0.0, 0.0, 0.0), bias_dps=(0.0, 0.0, 0.0), t=None):
        self.q = quat_normalize(np.asarray(q, dtype=float))
        self.b = np.radians(np.asarray(bias_dps, dtype=float))
        self.P = np.zeros((6, 6))
        self.P[:3, :3] = self._att_var * np.eye(3)
        if self.estimate_bias:
            self.P[3:, 3:] = self._bias_var * np.eye(3)
        self.t = t

    def initialize_from_accel(self, accel_g, bias_dps=(0.0, 0.0, 0.0), t=None):
        """Align roll/pitch to measured gravity; yaw is arbitrary (0)."""
        a = np.asarray(accel_g, dtype=float)
        n = np.linalg.norm(a)
        if n < 1e-9:
            raise ValueError("cannot initialise attitude from a zero accel")
        roll = math.atan2(a[1], a[2])
        pitch = math.atan2(-a[0], math.hypot(a[1], a[2]))
        self.initialize(quat_from_euler_zyx(roll, pitch, 0.0), bias_dps, t)

    # -- filter steps ------------------------------------------------------

    def predict(self, gyro_dps, dt):
        if not self.initialized:
            raise RuntimeError("AttitudeEKF.predict() before initialize()")
        dt = min(max(float(dt), 0.0), self.max_dt)
        if dt <= 0.0:
            return

        omega = np.radians(np.asarray(gyro_dps, dtype=float)) - self.b
        self.q = quat_normalize(quat_mul(self.q, quat_exp(omega * dt)))

        w = skew(omega)
        F = np.eye(6)
        F[:3, :3] += (-w + 0.5 * (w @ w) * dt) * dt
        if self.estimate_bias:
            F[:3, 3:] += (-np.eye(3) + 0.5 * w * dt) * dt

        Q = np.zeros((6, 6))
        Q[:3, :3] = self._q_att * dt * np.eye(3)
        if self.estimate_bias:
            Q[3:, 3:] = self._q_bias * dt * np.eye(3)

        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        if self.debug_checks:
            self._check()

    def update(self, accel_g):
        if not self.initialized:
            raise RuntimeError("AttitudeEKF.update() before initialize()")

        a = np.asarray(accel_g, dtype=float)
        n = np.linalg.norm(a)
        norm_dev = abs(n - 1.0)
        if n < self.accel_norm_min:
            self._last = EKFUpdate(False, "low_norm", math.inf, 1.0, norm_dev)
            return self._last
        if n > self.accel_norm_max:
            self._last = EKFUpdate(False, "high_norm", math.inf, 1.0, norm_dev)
            return self._last

        a_hat = a / n
        h = quat_to_rotmat(self.q).T @ Z_AXIS
        r = a_hat - h

        H = np.zeros((3, 6))
        H[:, :3] = skew(h)

        tol = self.accel_gate_tol
        inflate = 1.0 + self.accel_gate_gain * max(0.0, (norm_dev - tol) / tol) ** 2
        R_m = self._r_acc * inflate * np.eye(3)

        S = H @ self.P @ H.T + R_m
        d2 = float(r @ np.linalg.solve(S, r))
        if not math.isfinite(d2) or d2 > self.accel_reject_chi2:
            self._last = EKFUpdate(False, "rejected", d2, inflate, norm_dev)
            return self._last

        K = np.linalg.solve(S, H @ self.P).T        # P H^T S^-1
        if not self.estimate_bias:
            K[3:, :] = 0.0
        # The accelerometer cannot observe rotation about the measured
        # gravity direction (the null space of H = [h]x).  Tiny
        # yaw/tilt cross-covariances otherwise inject spurious yaw
        # corrections that make the attitude spiral under horizontal
        # acceleration.  Project the attitude rows of the gain onto the
        # observable plane so yaw stays purely gyro-integrated.
        K[:3, :] -= np.outer(h, h @ K[:3, :])
        dx = K @ r

        self.q = quat_normalize(quat_mul(self.q, quat_exp(dx[:3])))
        if self.estimate_bias:
            self.b = self.b + dx[3:]

        IKH = np.eye(6) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R_m @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        if not self.estimate_bias:
            self.P[3:, :] = 0.0
            self.P[:, 3:] = 0.0

        reason = "inflated" if inflate > 1.0 else "ok"
        self._last = EKFUpdate(True, reason, d2, inflate, norm_dev)
        if self.debug_checks:
            self._check()
        return self._last

    def step(self, gyro_dps, accel_g, dt):
        self.predict(gyro_dps, dt)
        return self.update(accel_g)

    # -- outputs -----------------------------------------------------------

    @property
    def quaternion(self):
        return None if self.q is None else self.q.copy()

    @property
    def bias_dps(self):
        return np.degrees(self.b)

    @property
    def covariance(self):
        return self.P.copy()

    def rotation_matrix(self):
        return quat_to_rotmat(self.q)

    def euler_deg(self):
        return tuple(math.degrees(v) for v in euler_zyx_from_quat(self.q))

    def last_update(self):
        return self._last

    def _check(self):
        if not np.all(np.isfinite(self.q)) or not np.all(np.isfinite(self.P)):
            raise AssertionError("non-finite EKF state")
        if abs(np.linalg.norm(self.q) - 1.0) > 1e-9:
            raise AssertionError("quaternion not normalised")
        if not self.estimate_bias:
            if np.any(self.P[3:, :]) or np.any(self.P[:, 3:]):
                raise AssertionError("bias covariance leaked while bias is off")


# ---------------------------------------------------------------------------
# Physically consistent simulator with ground truth
# ---------------------------------------------------------------------------

class AttitudeSimSource:
    """IMU simulator with an analytic orientation path and ground truth.

    Emits the firmware frame format and caches one truth dict per emitted
    frame; ``reader_loop`` attaches them to queue items via
    ``take_truths(n)``.  The path starts static (``start_delay_s`` then a
    smoothstep ``ramp_s``) so initialisation and bias estimation can be
    exercised, then follows slow Euler sinusoids.
    """

    F_ROLL = 0.10
    F_PITCH = 0.07
    F_YAW = 0.05

    def __init__(self, fs=200.0, seed=0,
                 bias_gyro_dps=(1.0, -0.7, 1.5),
                 bias_accel_g=(0.0, 0.0, 0.0),
                 noise_gyro_dps=0.3,
                 noise_accel_g=0.01,
                 linear_accel_g=0.0,
                 linear_freq_hz=0.6,
                 roll_amp_deg=20.0, pitch_amp_deg=15.0, yaw_amp_deg=30.0,
                 start_delay_s=1.5, ramp_s=2.5):
        self.fs = fs
        self.bias_gyro_dps = np.asarray(bias_gyro_dps, dtype=float)
        self.bias_accel_g = np.asarray(bias_accel_g, dtype=float)
        self.noise_gyro_dps = noise_gyro_dps
        self.noise_accel_g = noise_accel_g
        self.linear_accel_g = linear_accel_g
        self.linear_freq_hz = linear_freq_hz
        self.roll_amp = math.radians(roll_amp_deg)
        self.pitch_amp = math.radians(pitch_amp_deg)
        self.yaw_amp = math.radians(yaw_amp_deg)
        self.start_delay_s = start_delay_s
        self.ramp_s = ramp_s
        self._rng = np.random.default_rng(seed)
        self._t0 = time.monotonic()
        self._n = 0
        self._truths = []

    # -- truth model -------------------------------------------------------

    def _envelope(self, t):
        x = (t - self.start_delay_s) / self.ramp_s
        x = max(0.0, min(1.0, x))
        return x * x * (3.0 - 2.0 * x)

    def orientation(self, t):
        env = self._envelope(t)
        w = 2.0 * math.pi
        roll = env * self.roll_amp * math.sin(w * self.F_ROLL * t)
        pitch = env * self.pitch_amp * math.sin(w * self.F_PITCH * t + 0.6)
        yaw = env * self.yaw_amp * math.sin(w * self.F_YAW * t)
        return quat_from_euler_zyx(roll, pitch, yaw)

    def _truth_at(self, t):
        q = self.orientation(t)
        h = 1e-3
        dq = quat_mul(quat_conj(self.orientation(t - h)),
                      self.orientation(t + h))
        omega_b = quat_log(dq) / (2.0 * h)              # rad/s, body frame

        env = self._envelope(t)
        w = 2.0 * math.pi
        f = self.linear_freq_hz
        a_lin = env * self.linear_accel_g * np.array([
            math.sin(w * f * t),
            math.sin(w * f * t + 1.7),
            0.3 * math.sin(w * f * t + 0.4),
        ])
        f_b = quat_to_rotmat(q).T @ (a_lin + Z_AXIS)    # specific force, g
        return {
            "t_sim": t,
            "q": q.copy(),
            "euler_deg": tuple(math.degrees(v) for v in euler_zyx_from_quat(q)),
            "gyro_true_dps": np.degrees(omega_b),
            "accel_true_g": f_b.copy(),
            "bias_gyro_dps": self.bias_gyro_dps.copy(),
            "bias_accel_g": self.bias_accel_g.copy(),
        }

    def truth(self, t_sim):
        """Noise-free ground truth at a given simulation time."""
        return self._truth_at(t_sim)

    # -- frame emission ----------------------------------------------------

    def _sample(self, t):
        truth = self._truth_at(t)
        gyro = truth["gyro_true_dps"] + self.bias_gyro_dps
        accel = truth["accel_true_g"] + self.bias_accel_g
        gyro = gyro + self._rng.normal(0.0, self.noise_gyro_dps, 3)
        accel = accel + self._rng.normal(0.0, self.noise_accel_g, 3)
        vals = (accel[0], accel[1], accel[2], gyro[0], gyro[1], gyro[2])
        return vals, truth

    def read(self):
        time.sleep(0.02)
        target = int((time.monotonic() - self._t0) * self.fs)
        out = bytearray()
        while self._n < target and len(out) < 40 * FRAME:
            vals, truth = self._sample(self._n / self.fs)
            out += struct.pack("<2s6f2s", bytes((START1, START2)), *vals,
                               b"\r\n")
            self._truths.append(truth)
            self._n += 1
        return bytes(out)

    def take_truths(self, n):
        """Truth dicts for the last n parsed frames, in order."""
        out = self._truths[:n]
        del self._truths[:n]
        return out if len(out) == n else None

    def close(self):
        pass
