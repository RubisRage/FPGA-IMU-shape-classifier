#!/usr/bin/env python3
"""Live EKF attitude estimation (stage 2 of the pipeline).

Fuses the 6-axis IMU (accel + gyro) into a quaternion attitude estimate
and displays a 3D body-frame cube plus rolling roll/pitch/yaw traces.

* Accel in g (+Z up at rest), gyro in deg/s; no magnetometer, so yaw is
  gyro-integrated only and drift is expected.
* ``--bias`` (default) refines the gyro bias online; ``--no-bias``
  freezes it at the calibrated/static initial value, which reduces the
  filter exactly to the quaternion-only variant (easier FPGA port).
* The accelerometer update is gated when |``a``|-1 g is large (hand
  acceleration during drawing); the gate state is shown live.
* Euler traces use the continuous ZYX branch nearest the previous sample,
  so they stay aligned with the cube across pitch +-90 deg and yaw +-180 deg.
* ``--sim`` uses a physically consistent simulator with ground truth and
  reports the real attitude error.

Examples::

    python attitude_ekf_demo.py --sim
    python attitude_ekf_demo.py --sim --no-bias --gyro-bias 0 0 0
    python attitude_ekf_demo.py /dev/ttyUSB0 --gyro-bias 1.0 -0.7 1.5
    python attitude_ekf_demo.py --sim --duration 10 --no-plot
"""

import argparse
import math
import queue
import threading
import time
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from lib_attitude import (AttitudeEKF, AttitudeSimSource, euler_zyx_continuous,
                          quat_angle_error_deg, quat_to_rotmat)
from lib_filter import FilterBank
from lib_imu import NCH, FsEstimator, SerialSource, reader_loop

REDRAW_INTERVAL = 0.05
MAX_PLOT_POINTS = 1200
AXIS_COLORS = ("tab:red", "tab:green", "tab:blue")

CUBE = np.array([[x, y, z]
                 for x in (-0.5, 0.5)
                 for y in (-0.5, 0.5)
                 for z in (-0.5, 0.5)])
CUBE_EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8)
              if np.count_nonzero(CUBE[i] != CUBE[j]) == 1]


def _nice_limit(v):
    if v <= 0.0:
        return 1.0
    base = 10.0 ** math.floor(math.log10(v))
    for m in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0):
        if v <= m * base:
            return m * base
    return 10.0 * base


def _decimate(t, y):
    step = max(1, len(t) // MAX_PLOT_POINTS)
    if step == 1:
        return t, y
    return np.append(t[::step], t[-1]), np.append(y[::step], y[-1])


class Estimator:
    """Filtering + initialisation + per-sample EKF stepping."""

    def __init__(self, args, fs0):
        self.args = args
        self.ekf = None
        self.bank = FilterBank(args.cutoff, fs0, NCH) if args.cutoff > 0 else None
        self.accel_bias = np.asarray(args.accel_bias, dtype=float)
        self.fs_nominal = fs0
        self.primed = False

        self.init_t0 = None
        self.acc_sum = np.zeros(3)
        self.gyro_sum = np.zeros(3)
        self.gyro_sq = np.zeros(3)
        self.n_init = 0

        self.t_prev = None
        self.n_samples = 0
        self.n_dropouts = 0
        self.gate_counts = {}
        self.err_sum = 0.0
        self.err_sq = 0.0
        self.err_max = 0.0
        self.err_n = 0
        self.last_truth = None

    def set_fs(self, fs):
        if fs <= 0.0:
            return
        self.fs_nominal = fs
        if self.bank is not None:
            self.bank.set_fs(fs)

    def _nominal_dt(self):
        return 1.0 / self.fs_nominal if self.fs_nominal > 0 else 0.002

    def process(self, t, vals, truth=None):
        """Consume one sample; return an estimate tuple or None (init)."""
        vals = np.asarray(vals, dtype=float)
        if self.bank is not None:
            if not self.primed:
                self.bank.reset(vals)
                self.primed = True
            vals = np.asarray(self.bank(vals), dtype=float)

        if self.ekf is None:
            self._collect_init(t, vals)
            return None

        dt = self._nominal_dt() if self.t_prev is None else t - self.t_prev
        if dt <= 0.0:
            dt = self._nominal_dt()
        if dt > self.ekf.max_dt:
            self.n_dropouts += 1
            dt = self.ekf.max_dt
        dt = max(dt, 1e-4)

        upd = self.ekf.step(vals[3:6], vals[0:3] - self.accel_bias, dt)
        self.t_prev = t
        self.n_samples += 1
        self.gate_counts[upd.reason] = self.gate_counts.get(upd.reason, 0) + 1

        err = None
        truth_euler = None
        if truth is not None:
            err = quat_angle_error_deg(self.ekf.quaternion, truth["q"])
            self.err_sum += err
            self.err_sq += err * err
            self.err_max = max(self.err_max, err)
            self.err_n += 1
            truth_euler = truth["euler_deg"]
            self.last_truth = truth

        truth_q = truth["q"] if truth is not None else None
        return (t, self.ekf.euler_deg(), truth_euler, err, upd,
                self.ekf.quaternion, self.ekf.bias_dps, truth_q)

    def _collect_init(self, t, vals):
        if self.init_t0 is None:
            self.init_t0 = t
        self.acc_sum += vals[0:3]
        self.gyro_sum += vals[3:6]
        self.gyro_sq += vals[3:6] ** 2
        self.n_init += 1
        if self.args.init_time > 0.0 and t - self.init_t0 < self.args.init_time:
            return

        acc_mean = self.acc_sum / self.n_init
        gyro_mean = self.gyro_sum / self.n_init
        gyro_std = np.sqrt(np.maximum(self.gyro_sq / self.n_init - gyro_mean ** 2, 0.0))
        if np.max(gyro_std) > 2.0 or abs(np.linalg.norm(acc_mean) - 1.0) > 0.1:
            print("warning: motion during initialisation; static means may be biased")

        b0 = np.asarray(self.args.gyro_bias, dtype=float) \
            if self.args.gyro_bias is not None else gyro_mean
        self.ekf = AttitudeEKF(
            estimate_bias=self.args.bias,
            gyro_noise_deg_sqrt_s=self.args.q_angle,
            bias_rw_dps_sqrt_s=self.args.q_bias,
            accel_noise_g=self.args.r_accel,
            accel_gate_tol_g=self.args.gate_tol,
            accel_gate_gain=self.args.gate_gain,
            accel_reject_chi2=self.args.gate_chi2,
            att_init_std_deg=self.args.att_p0,
            bias_init_std_dps=self.args.bias_p0)
        self.ekf.initialize_from_accel(acc_mean - self.accel_bias, bias_dps=b0)
        self.t_prev = t

    def summary(self, fs_display):
        print("\n== summary ==")
        print(f"samples: {self.n_samples}   fs: {fs_display:.1f} Hz   "
              f"dt dropouts: {self.n_dropouts}")
        if self.ekf is None:
            print("filter never initialised")
            return
        if self.err_n:
            mean = self.err_sum / self.err_n
            rms = math.sqrt(self.err_sq / self.err_n)
            print(f"attitude error vs truth: mean {mean:.2f} deg  rms {rms:.2f} deg"
                  f"  max {self.err_max:.2f} deg  (n={self.err_n})")
        print(f"bias estimate: {np.round(self.ekf.bias_dps, 3)} dps  "
              f"(online {'ON' if self.args.bias else 'OFF'})")
        if self.last_truth is not None:
            print(f"bias truth:    {np.round(self.last_truth['bias_gyro_dps'], 3)} dps")
        total = sum(self.gate_counts.values())
        if total:
            def pct(name):
                return 100.0 * self.gate_counts.get(name, 0) / total
            print(f"gate: ok {pct('ok'):.1f}%  inflated {pct('inflated'):.1f}%  "
                  f"rejected {pct('rejected'):.1f}%  "
                  f"low_norm {pct('low_norm'):.1f}%  high_norm {pct('high_norm'):.1f}%")


class AttitudeView:
    """3D cube + Euler traces; updated from estimate tuples."""

    # Minimum +-y span per trace (deg): roll, pitch, yaw.
    Y_INIT = (5.0, 5.0, 10.0)

    def __init__(self, cutoff, window, bias_on):
        self.cutoff = cutoff
        self.window = window
        self.bias_on = bias_on
        self.t0 = None
        self.t_last = None
        self.deques_est = [deque() for _ in range(3)]
        self.deques_truth = [deque() for _ in range(3)]
        self.euler_prev = [None, None]
        self.ylim = list(self.Y_INIT)
        self.last_update = None
        self.last_err = None
        self.last_bias = np.zeros(3)
        self.R = np.eye(3)
        self.R_truth = None
        self._build()

    # -- construction ------------------------------------------------------

    def _build(self):
        self.fig = plt.figure(figsize=(12.5, 7.5))
        gs = self.fig.add_gridspec(3, 2, width_ratios=[1.15, 1.35],
                                   left=0.03, right=0.98, top=0.90,
                                   bottom=0.07, wspace=0.12, hspace=0.20)
        self.ax3d = self.fig.add_subplot(gs[:, 0], projection="3d")
        self.ax3d.set_xlim(-1.2, 1.2)
        self.ax3d.set_ylim(-1.2, 1.2)
        self.ax3d.set_zlim(-1.2, 1.2)
        self.ax3d.set_box_aspect((1, 1, 1))
        self.ax3d.set_proj_type("ortho")
        self.ax3d.view_init(elev=20, azim=-60)
        self.ax3d.set_axis_off()

        for k, (c, label) in enumerate(zip(AXIS_COLORS, "XYZ")):
            tip = np.zeros(3)
            tip[k] = 1.1
            self.ax3d.plot([0, tip[0]], [0, tip[1]], [0, tip[2]],
                           color=c, lw=0.8, alpha=0.30)
            self.ax3d.text(tip[0], tip[1], tip[2], label, color=c,
                           alpha=0.6, fontsize=8)

        self.cube = Line3DCollection([], colors="k", linewidths=1.2)
        self.ax3d.add_collection3d(self.cube)
        self.cube_truth = Line3DCollection([], colors="0.5", linewidths=0.8,
                                           linestyles="--")
        self.ax3d.add_collection3d(self.cube_truth)
        self.triad = [self.ax3d.plot([], [], [], color=c, lw=2.2)[0]
                      for c in AXIS_COLORS]
        self.status = self.ax3d.text2D(0.02, 0.97, "", transform=self.ax3d.transAxes,
                                       family="monospace", fontsize=8, va="top")

        self.trace_axes, self.lines_est, self.lines_truth = [], [], []
        for i, name in enumerate(("Roll", "Pitch", "Yaw")):
            share = self.trace_axes[0] if self.trace_axes else None
            ax = self.fig.add_subplot(gs[i, 1], sharex=share)
            ax.set_title(name, fontsize=10)
            ax.set_ylabel("deg", fontsize=8)
            ax.set_ylim(-self.Y_INIT[i], self.Y_INIT[i])
            ax.grid(True, alpha=0.3)
            est, = ax.plot([], [], color="tab:blue", lw=1.4, label="EKF")
            truth, = ax.plot([], [], color="0.35", lw=0.9, ls="--",
                             label="truth (sim)")
            if i == 0:
                ax.legend(loc="upper right", fontsize=7)
            self.trace_axes.append(ax)
            self.lines_est.append(est)
            self.lines_truth.append(truth)

        self.suptitle = self.fig.suptitle("IMU attitude EKF")
        try:
            self.fig.canvas.manager.set_window_title("Attitude EKF demo")
        except AttributeError:
            pass

    # -- data intake -------------------------------------------------------

    def _display_euler(self, idx, euler_deg):
        """Continuous ZYX branch; keeps traces agreeing with the cube."""
        current = tuple(math.radians(v) for v in euler_deg)
        ref = self.euler_prev[idx]
        if ref is not None:
            current = euler_zyx_continuous(current, ref)
        self.euler_prev[idx] = current
        return tuple(math.degrees(v) for v in current)

    def add(self, t, euler, truth_euler, err, update, quat, bias_dps,
            truth_q=None):
        if self.t0 is None:
            self.t0 = t
        vals = self._display_euler(0, euler)
        for i in range(3):
            self.deques_est[i].append((t, vals[i]))
        if truth_euler is not None:
            tvals = self._display_euler(1, truth_euler)
            for i in range(3):
                self.deques_truth[i].append((t, tvals[i]))
        self.last_update = update
        self.last_err = err
        self.last_bias = bias_dps
        self.R = quat_to_rotmat(quat)
        self.R_truth = quat_to_rotmat(truth_q) if truth_q is not None else None
        self.t_last = t
        self._prune(t)

    def _prune(self, t_now):
        t_lo = t_now - 1.2 * self.window
        for dq in self.deques_est + self.deques_truth:
            while dq and dq[0][0] < t_lo:
                dq.popleft()

    # -- rendering ---------------------------------------------------------

    def _set_cube(self, coll, R):
        v = CUBE @ R.T
        coll.set_segments([[v[i], v[j]] for i, j in CUBE_EDGES])

    def draw(self, fs_display):
        if self.t_last is None:
            return
        t_rel = self.t_last - self.t0
        left = max(0.0, t_rel - self.window)
        right = max(self.window, t_rel)

        self._set_cube(self.cube, self.R)
        if self.R_truth is not None:
            self._set_cube(self.cube_truth, self.R_truth)
        else:
            self.cube_truth.set_segments([])
        for k, line in enumerate(self.triad):
            axis = self.R[:, k]
            line.set_data_3d([0, axis[0]], [0, axis[1]], [0, axis[2]])

        for i, ax in enumerate(self.trace_axes):
            ymax = 0.0
            for dq, line in ((self.deques_est[i], self.lines_est[i]),
                             (self.deques_truth[i], self.lines_truth[i])):
                if not dq:
                    continue
                data = np.asarray(dq, dtype=float)
                t = data[:, 0] - self.t0
                y = data[:, 1]
                mask = t >= left
                t, y = _decimate(t[mask], y[mask])
                line.set_data(t, y)
                if y.size:
                    ymax = max(ymax, float(np.max(np.abs(y))))
            # ``Line2D.set_data`` does not update the axes data limits, so
            # autoscaling never sees the traces; and the old one-way growth
            # meant the axes stayed at matplotlib's empty-axis range until
            # the signal exceeded the initial +-90/+-180 span.  Fit the y
            # span to the visible data explicitly: grow as soon as the trace
            # nears the edge, shrink only when it uses less than 3/4 of the
            # span (hysteresis against limit churn).
            want = _nice_limit(max(ymax * 1.15, self.Y_INIT[i]))
            if want > self.ylim[i] or 4.0 * want < 3.0 * self.ylim[i]:
                self.ylim[i] = want
                ax.set_ylim(-want, want)
            ax.set_xlim(left, right)

        lines = [f"fs {fs_display:5.0f} Hz   LPF {self.cutoff:g} Hz   "
                 f"bias {'ON' if self.bias_on else 'OFF'}"]
        if self.last_update is not None:
            lines.append(f"gate {self.last_update.reason:<9s} "
                         f"|a|-1 = {self.last_update.norm_dev:.3f} g")
        if self.last_err is not None:
            lines.append(f"att err {self.last_err:5.2f} deg")
        lines.append(f"bias   {np.round(self.last_bias, 2)} dps")
        self.status.set_text("\n".join(lines))
        self.suptitle.set_text(
            f"IMU attitude EKF  |  fs = {fs_display:.0f} Hz  |  "
            f"cutoff {self.cutoff:g} Hz  |  bias {'ON' if self.bias_on else 'OFF'}")
        self.fig.canvas.draw_idle()


def parse_args():
    p = argparse.ArgumentParser(
        description="Live EKF attitude estimation (accel + gyro).")
    p.add_argument("port", nargs="?", default="/dev/ttyUSB1")
    p.add_argument("--baud", type=int, default=4_000_000)
    p.add_argument("--sim", action="store_true",
                   help="physically consistent simulator with ground truth")
    p.add_argument("--duration", type=float, default=0.0,
                   help="stop after N seconds (0 = until the window closes)")
    p.add_argument("--fs", type=float, default=0.0,
                   help="fixed sample rate in Hz; 0 = estimate (sim: 200)")
    p.add_argument("--cutoff", type=float, default=10.0,
                   help="low-pass cutoff in Hz; 0 disables pre-filtering")
    p.add_argument("--window", type=float, default=10.0,
                   help="trace time window in s (default 10)")
    p.add_argument("--bias", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="refine gyro bias online (default); --no-bias freezes it")
    p.add_argument("--gyro-bias", nargs=3, type=float, default=None,
                   metavar=("GX", "GY", "GZ"),
                   help="calibrated gyro bias in dps (default: static mean)")
    p.add_argument("--accel-bias", nargs=3, type=float,
                   default=(0.0, 0.0, 0.0), metavar=("AX", "AY", "AZ"),
                   help="accelerometer offset in g (subtracted)")
    p.add_argument("--init-time", type=float, default=1.0,
                   help="static averaging window in s; 0 = first sample")

    p.add_argument("--q-angle", type=float, default=0.5,
                   help="gyro white-noise density, deg/sqrt(s)")
    p.add_argument("--q-bias", type=float, default=0.02,
                   help="bias random walk, dps/sqrt(s)")
    p.add_argument("--r-accel", type=float, default=0.02,
                   help="normalized accel noise sigma (g)")
    p.add_argument("--att-p0", type=float, default=5.0,
                   help="initial attitude std, deg")
    p.add_argument("--bias-p0", type=float, default=0.2,
                   help="initial bias std, dps (match calibration confidence)")
    p.add_argument("--gate-tol", type=float, default=0.08,
                   help="soft norm-gate tolerance in g")
    p.add_argument("--gate-gain", type=float, default=50.0)
    p.add_argument("--gate-chi2", type=float, default=16.0,
                   help="hard Mahalanobis gate (3 DOF)")

    p.add_argument("--sim-bias-gyro", nargs=3, type=float,
                   default=(1.0, -0.7, 1.5), metavar=("GX", "GY", "GZ"))
    p.add_argument("--sim-noise-gyro", type=float, default=0.3,
                   help="sim gyro noise std, dps")
    p.add_argument("--sim-noise-accel", type=float, default=0.01,
                   help="sim accel noise std, g")
    p.add_argument("--sim-linear", type=float, default=0.0,
                   help="linear acceleration amplitude, g (gating test)")
    p.add_argument("--sim-linear-freq", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-plot", action="store_true",
                   help="headless run; prints the summary only")
    return p.parse_args()


def main():
    args = parse_args()
    fs_fixed = args.fs > 0.0

    if args.sim:
        source = AttitudeSimSource(
            fs=args.fs if fs_fixed else 200.0,
            seed=args.seed,
            bias_gyro_dps=args.sim_bias_gyro,
            noise_gyro_dps=args.sim_noise_gyro,
            noise_accel_g=args.sim_noise_accel,
            linear_accel_g=args.sim_linear,
            linear_freq_hz=args.sim_linear_freq)
        fs0 = source.fs if not fs_fixed else args.fs
        print(f"simulation source @ {source.fs:.0f} Hz  "
              f"truth bias {args.sim_bias_gyro} dps")
    else:
        source = SerialSource(args.port, args.baud)
        fs0 = args.fs if fs_fixed else 500.0
        print(f"opened {args.port} @ {args.baud} baud")

    q = queue.Queue(maxsize=100_000)
    fs_est = FsEstimator()
    stop = threading.Event()
    th = threading.Thread(target=reader_loop,
                          args=(source, q, stop, fs_est), daemon=True)
    th.start()

    runner = Estimator(args, fs0)
    view = None if args.no_plot else AttitudeView(args.cutoff, args.window,
                                                  args.bias)
    t_start = time.monotonic()
    t_last_draw = 0.0
    try:
        while view is None or plt.fignum_exists(view.fig.number):
            items = []
            try:
                while len(items) < 50_000:
                    items.append(q.get_nowait())
            except queue.Empty:
                pass

            for item in items:
                if len(item) == 3:
                    t, vals, truth = item
                else:
                    t, vals = item
                    truth = None
                res = runner.process(t, vals, truth)
                if res is not None and view is not None:
                    view.add(*res)

            if not fs_fixed and fs_est.value > 0.0:
                runner.set_fs(fs_est.value)

            now = time.monotonic()
            if view is not None and now - t_last_draw >= REDRAW_INTERVAL:
                fs_display = fs_est.value if fs_est.value > 0.0 else fs0
                view.draw(fs_display)
                t_last_draw = now

            if view is None:
                time.sleep(0.01)
            else:
                plt.pause(0.01)
            if args.duration > 0.0 and now - t_start >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        th.join(timeout=1.0)
        source.close()
        fs_display = fs_est.value if fs_est.value > 0.0 else fs0
        runner.summary(fs_display)
        if view is not None:
            plt.close(view.fig)


if __name__ == "__main__":
    main()
