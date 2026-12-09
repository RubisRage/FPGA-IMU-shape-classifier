#!/usr/bin/env python3
"""Headless verification for the attitude EKF (dev-only).

Checks, in order:

* quaternion utilities (exp/log round-trip, Euler consistency, rotation
  matrix orthonormality);
* the Euler trace display: raw extraction jumps by 180-360 deg when the
  motion crosses pitch = +-90 deg or yaw = +-180 deg, the continuous
  branch does not, and it still reconstructs the cube's rotation;
* the trace view's y-axes fit the visible data instead of staying at
  matplotlib's default empty-axis range (``set_data`` does not autoscale);
* the pre-filter coefficients against ``scipy.signal.butter`` (scipy is
  allowed here and nowhere in the runtime modules);
* the accelerometer Jacobian against finite differences of
  ``h(q) = R(q).T z`` -- this is the sign-sensitive check that pins down
  ``H = +[h]x`` for ``r = a_hat - h``;
* the error-state transition matrix against finite differences of the
  exact quaternion propagation;
* simulator physical consistency (gyro integration reproduces the truth
  path; specific force matches ``R.T z`` at rest);
* closed-loop accuracy with defaults (static start, 30 s slow rotation);
* static convergence of roll/pitch and the x/y bias;
* the bias toggle: exact bias-off invariance, x/y observability, and the
  physically unobservable yaw bias (both modes drift identically);
* gating benefit under 0.5 g horizontal acceleration;
* reproducibility with a fixed seed;
* CLI smoke runs of both live demos under the Agg backend.

Run::

    python3 verify_attitude_ekf.py

Exits non-zero on the first failed group.  Wall-clock threading in the
live demo makes its summary timing-dependent, so the CLI checks assert
exit status and that a summary was produced, not exact numbers;
determinism is asserted on the offline (non-threaded) simulator instead.
"""

import math
import os
import subprocess
import sys
import time

import numpy as np

from lib_attitude import (AttitudeEKF, AttitudeSimSource, EKFUpdate, Z_AXIS,
                          euler_zyx_continuous, euler_zyx_from_quat,
                          quat_angle_error_deg, quat_conj, quat_exp,
                          quat_from_euler_zyx, quat_log, quat_mul,
                          quat_normalize, quat_to_rotmat, skew)
from lib_filter import Biquad

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def closed_loop(estimate_bias=True, truth_bias=(1.0, -0.7, 1.5),
                prior=None, T=12.0, linear=0.0, gate=True, seed=0):
    """Run the simulator + EKF offline (no threads, exact dt)."""
    sim = AttitudeSimSource(fs=200.0, seed=seed, bias_gyro_dps=truth_bias,
                            linear_accel_g=linear)
    kw = dict(estimate_bias=estimate_bias)
    if not gate:
        kw.update(accel_gate_tol_g=10.0, accel_reject_chi2=1e9)
    ekf = AttitudeEKF(**kw)
    dt = 1.0 / sim.fs
    n0 = max(1, int(round(1.0 * sim.fs)))          # 1 s static initialisation
    acc = np.zeros(3)
    gyr = np.zeros(3)
    for k in range(n0):
        vals, _ = sim._sample(k * dt)
        acc += vals[:3]
        gyr += vals[3:]
    b0 = gyr / n0 if prior is None else np.asarray(prior, dtype=float)
    ekf.initialize_from_accel(acc / n0, bias_dps=b0)
    b_start = ekf.bias_dps.copy()

    errs, times, reasons = [], [], {}
    p_bias_max = 0.0
    truth_q = None
    for k in range(n0, int(round(T * sim.fs))):
        vals, truth = sim._sample(k * dt)
        upd = ekf.step(vals[3:], vals[:3], dt)
        reasons[upd.reason] = reasons.get(upd.reason, 0) + 1
        errs.append(quat_angle_error_deg(ekf.quaternion, truth["q"]))
        times.append(k * dt)
        truth_q = truth["q"]
        p_bias_max = max(p_bias_max, float(np.max(np.abs(ekf.P[3:, :]))))
    errs = np.asarray(errs)
    total = sum(reasons.values()) or 1
    return {
        "mean": float(errs.mean()), "rms": float(np.sqrt((errs ** 2).mean())),
        "max": float(errs.max()), "errs": errs, "times": np.asarray(times),
        "final_bias": ekf.bias_dps.copy(), "b0": b0,
        "final_q": ekf.quaternion, "truth_q": truth_q,
        "bias_drift": float(np.max(np.abs(ekf.bias_dps - b_start))),
        "reasons": reasons,
        "rejected_frac": reasons.get("rejected", 0) / total,
        "inflated_frac": reasons.get("inflated", 0) / total,
        "p_bias_max": p_bias_max,
    }


def yaw_deg(q):
    return math.degrees(euler_zyx_from_quat(q)[2])


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------------------
# Quaternion and filter maths
# ---------------------------------------------------------------------------

@test
def test_quaternion_utils():
    # quat_log returns the shortest arc, so the round-trip holds while
    # |v| < pi (the 1.0 scale is 2.29 rad).
    for scale in (0.01, 0.5, 1.0):
        v = np.array([1.0, -2.0, 0.5]) * scale
        q = quat_exp(v)
        assert abs(np.linalg.norm(q) - 1.0) < 1e-12
        assert np.allclose(quat_log(q), v, atol=1e-12), "exp/log round-trip"
    q = quat_from_euler_zyx(0.3, -0.2, 0.7)
    r, p, y = euler_zyx_from_quat(q)
    assert max(abs(r - 0.3), abs(p + 0.2), abs(y - 0.7)) < 1e-12
    R = quat_to_rotmat(q)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12), "rotation not orthogonal"
    assert abs(np.linalg.det(R) - 1.0) < 1e-12
    assert quat_angle_error_deg(q, -q) < 1e-9, "q and -q are one attitude"
    assert abs(quat_angle_error_deg(q, quat_normalize(quat_mul(
        q, quat_exp(np.array([0.0, 0.0, 0.0]))))) - 0.0) < 1e-9


@test
def test_euler_display_continuity():
    """Traces must follow the cube (same rotation) without representation jumps.

    A smooth quaternion path crossing pitch = 90 deg and yaw = +-180 deg
    makes the raw ``euler_zyx_from_quat`` output jump by 180-360 deg in
    one sample even though the attitude is continuous.  The display
    helper picks the equivalent Euler branch nearest the previous sample:
    the trace must then stay continuous and still reconstruct the same
    rotation matrix the cube is drawn from.
    """
    paths = [
        # roll, pitch (crosses +90), yaw (crosses 180)
        lambda t: (math.radians(20.0), math.radians(170.0 * t),
                   math.radians(170.0 + 20.0 * t)),
        # yaw wrap only, with pitch/roll away from singularity
        lambda t: (math.radians(5.0), math.radians(10.0),
                   math.radians(175.0 + 10.0 * t)),
    ]
    n = 400
    for make in paths:
        qs, raws = [], []
        for i in range(n):
            q = quat_from_euler_zyx(*make(i / (n - 1)))
            qs.append(q)
            raws.append(euler_zyx_from_quat(q))

        raw_jump = max(_max_step(raws[i - 1], raws[i])
                       for i in range(1, n))
        assert raw_jump > math.radians(90.0), \
            f"test path does not exercise the Euler singularity ({raw_jump:.1f} deg)"

        shown = [raws[0]]
        for i in range(1, n):
            shown.append(euler_zyx_continuous(raws[i], shown[-1]))
        disp_jump = max(_max_step(shown[i - 1], shown[i]) for i in range(1, n))
        assert disp_jump < math.radians(3.0), \
            f"display Euler still jumps by {math.degrees(disp_jump):.1f} deg"

        # The displayed branch must be the same attitude as the cube.
        for q, e in zip(qs, shown):
            q_shown = quat_from_euler_zyx(*e)
            assert quat_angle_error_deg(q_shown, q) < 1e-4, \
                f"display Euler no longer matches the cube rotation ({e})"
            assert np.allclose(quat_to_rotmat(q_shown), quat_to_rotmat(q),
                               atol=1e-9)


def _max_step(a, b):
    return max(abs(b[i] - a[i]) for i in range(3))


@test
def test_view_trace_scaling():
    """The trace y-axes must fit the visible data for ordinary motion.

    Autoscaling never sees lines updated through ``set_data``, and the
    old one-way growth left the axes at matplotlib's empty range until
    the signal exceeded +-90 deg.  Feed a modest synthetic motion and
    require each axis to contain the data and not be more than 3x its
    span.
    """
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import attitude_ekf_demo as demo

    amps = (20.0, 12.0, 25.0)
    view = demo.AttitudeView(cutoff=10.0, window=10.0, bias_on=True)
    upd = EKFUpdate(True, "ok", 0.0, 1.0, 0.0)
    t0 = time.monotonic()
    for k in range(400):
        t = t0 + 0.005 * k
        e = tuple(a * math.sin(0.01 * k + 0.7 * i)
                  for i, a in enumerate(amps))
        q = quat_from_euler_zyx(*[math.radians(v) for v in e])
        view.add(t, e, None, 0.3, upd, q, np.zeros(3))
    view.draw(200.0)
    view.fig.canvas.draw()
    try:
        for i, ax in enumerate(view.trace_axes):
            lo, hi = ax.get_ylim()
            y = np.asarray(view.lines_est[i].get_ydata(), dtype=float)
            assert y.size and float(np.max(np.abs(y))) > 1.0
            assert lo <= y.min() and hi >= y.max(), \
                f"{ax.get_title()} clipped: data [{y.min():.1f}, {y.max():.1f}]" \
                f" axis [{lo:.1f}, {hi:.1f}]"
            span = float(y.max() - y.min())
            assert hi - lo < 3.0 * span, \
                f"{ax.get_title()} axis too wide: {hi - lo:.1f} deg" \
                f" for {span:.1f} deg of data"
    finally:
        plt.close(view.fig)


@test
def test_filter_coefficients():
    from scipy.signal import butter
    for fc, fs in ((10.0, 200.0), (5.0, 100.0), (20.0, 500.0), (1.0, 50.0)):
        b, a = butter(2, fc, fs=fs)
        f = Biquad(fc, fs)
        got = np.array([f.b0, f.b1, f.b2, f.a1, f.a2])
        want = np.array([b[0], b[1], b[2], a[1], a[2]])
        assert np.allclose(got, want, atol=1e-12), f"biquad mismatch at {fc}/{fs}"


@test
def test_measurement_jacobian():
    q0 = quat_from_euler_zyx(0.3, -0.2, 0.7)
    h0 = quat_to_rotmat(q0).T @ Z_AXIS
    eps = 1e-6
    numeric = np.zeros((3, 3))
    for k in range(3):
        d = np.zeros(3)
        d[k] = eps
        qp = quat_mul(q0, quat_exp(d))         # right (body-frame) perturbation
        numeric[:, k] = (quat_to_rotmat(qp).T @ Z_AXIS - h0) / eps
    assert np.allclose(numeric, skew(h0), atol=2e-6), \
        "dh/ddtheta must be +[h]x for r = a_hat - h"


@test
def test_transition_matrix():
    q_hat = quat_from_euler_zyx(0.4, -0.3, 0.9)
    b_hat = np.radians([4.0, -3.0, 2.0])
    omega = np.radians([30.0, -20.0, 45.0])
    dt = 0.01
    eps = 1e-6

    w = skew(omega - b_hat)                     # bias-corrected rate
    F = np.eye(6)
    F[:3, :3] += (-w + 0.5 * (w @ w) * dt) * dt
    F[:3, 3:] += (-np.eye(3) + 0.5 * w * dt) * dt

    def advance(q, b):
        return quat_mul(q, quat_exp((omega - b) * dt))

    q_ref = advance(q_hat, b_hat)
    numeric = np.zeros((6, 6))
    for k in range(3):                          # attitude perturbations
        d = np.zeros(3)
        d[k] = eps
        q_t = quat_mul(q_hat, quat_exp(d))
        dq = quat_mul(quat_conj(q_ref), advance(q_t, b_hat))
        numeric[:3, k] = quat_log(dq) / eps
        numeric[3:, k] = 0.0
    for j in range(3):                          # bias perturbations
        db = np.zeros(3)
        db[j] = eps
        dq = quat_mul(quat_conj(q_ref), advance(q_hat, b_hat + db))
        numeric[:3, 3 + j] = quat_log(dq) / eps
        numeric[3:, 3 + j] = db / eps
    assert np.allclose(numeric, F, atol=2e-6, rtol=1e-5), \
        "error-state transition disagrees with exact propagation"


@test
def test_update_reduces_error():
    q_true = quat_from_euler_zyx(0.15, -0.10, 0.40)
    ekf = AttitudeEKF(estimate_bias=False, att_init_std_deg=10.0)
    q_bad = quat_mul(q_true, quat_exp(np.array([0.2, 0.0, 0.0])))
    ekf.initialize(q_bad, bias_dps=(0.0, 0.0, 0.0))
    before = quat_angle_error_deg(ekf.quaternion, q_true)
    upd = ekf.update(quat_to_rotmat(q_true).T @ Z_AXIS)
    after = quat_angle_error_deg(ekf.quaternion, q_true)
    assert upd.used and upd.reason == "ok"
    assert after < before, f"update increased error ({before:.2f} -> {after:.2f})"


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

@test
def test_sim_consistency():
    sim = AttitudeSimSource(fs=200.0, linear_accel_g=0.3)
    dt = 1.0 / sim.fs
    q = sim.orientation(0.0)
    for k in range(1, 2001):
        truth = sim.truth(k * dt)
        q = quat_normalize(quat_mul(
            q, quat_exp(np.radians(truth["gyro_true_dps"]) * dt)))
    err = quat_angle_error_deg(q, sim.orientation(2000 * dt))
    assert err < 0.2, f"gyro integration mismatch {err:.3f} deg over 10 s"

    rest = AttitudeSimSource(fs=200.0, linear_accel_g=0.0, seed=1)
    t = rest.truth(0.0)
    assert np.allclose(t["accel_true_g"], [0.0, 0.0, 1.0], atol=1e-12), \
        "accelerometer at rest must read +1 g on z"
    t = rest.truth(5.0)
    assert np.allclose(t["accel_true_g"],
                       quat_to_rotmat(t["q"]).T @ Z_AXIS, atol=1e-12)


# ---------------------------------------------------------------------------
# Closed-loop behaviour
# ---------------------------------------------------------------------------

@test
def test_static_convergence():
    res = closed_loop(T=1.6)
    static = res["errs"][res["times"] < 1.5]
    assert static.mean() < 0.5, f"static attitude error {static.mean():.2f} deg"
    assert static.max() < 1.0, f"static max error {static.max():.2f} deg"
    db = np.abs(res["final_bias"][:2] - np.array([1.0, -0.7]))
    assert np.all(db < 0.1), f"x/y bias not converged: {res['final_bias']}"


@test
def test_slow_rotation():
    res = closed_loop(T=30.0)
    assert res["rms"] < 2.0, f"RMS {res['rms']:.2f} deg"
    assert res["max"] < 6.0, f"max {res['max']:.2f} deg"


@test
def test_bias_off_invariant():
    res = closed_loop(estimate_bias=False, T=6.0)
    assert res["p_bias_max"] == 0.0, "bias covariance leaked with bias off"
    assert res["bias_drift"] == 0.0, "bias moved with bias off"
    assert res["rms"] < 1.0, f"bias-off RMS {res['rms']:.2f} deg"


@test
def test_xy_bias_observable():
    truth = (1.0, -0.7, 0.0)
    on = closed_loop(estimate_bias=True, truth_bias=truth, prior=(0, 0, 0), T=20.0)
    off = closed_loop(estimate_bias=False, truth_bias=truth, prior=(0, 0, 0), T=20.0)
    assert on["mean"] < off["mean"], \
        f"bias-on {on['mean']:.2f} deg not better than bias-off {off['mean']:.2f}"
    err = np.abs(on["final_bias"][:2] - np.array(truth[:2]))
    assert np.all(err < 0.6), f"x/y bias estimate {on['final_bias']}"


@test
def test_yaw_bias_unobservable():
    # Without a magnetometer a pure yaw bias cannot be estimated; both
    # modes must drift the same amount and the z-bias estimate must stay put.
    truth = (0.0, 0.0, 2.0)
    on = closed_loop(estimate_bias=True, truth_bias=truth, prior=(0, 0, 0), T=16.0)
    off = closed_loop(estimate_bias=False, truth_bias=truth, prior=(0, 0, 0), T=16.0)
    yaw_on = abs(wrap_deg(yaw_deg(on["final_q"]) - yaw_deg(on["truth_q"])))
    yaw_off = abs(wrap_deg(yaw_deg(off["final_q"]) - yaw_deg(off["truth_q"])))
    assert yaw_on > 15.0 and yaw_off > 15.0, \
        f"yaw drift too small: on {yaw_on:.1f}, off {yaw_off:.1f}"
    assert abs(yaw_on - yaw_off) < 10.0, \
        f"unexpected yaw-bias observability: on {yaw_on:.1f}, off {yaw_off:.1f}"
    assert abs(on["final_bias"][2]) < 0.5, \
        f"z bias should stay unadapted, got {on['final_bias']}"


@test
def test_gating_effect():
    on = closed_loop(T=12.0, linear=0.5, gate=True)
    off = closed_loop(T=12.0, linear=0.5, gate=False)
    assert on["mean"] < 0.5 * off["mean"], \
        f"gate-on {on['mean']:.1f} deg vs gate-off {off['mean']:.1f} deg"
    assert on["rejected_frac"] > 0.2, \
        f"rejection fraction {on['rejected_frac']:.2f} too low"
    assert on["inflated_frac"] > 0.1, \
        f"inflation fraction {on['inflated_frac']:.2f} too low"


@test
def test_determinism():
    a = closed_loop(T=8.0, seed=3)
    b = closed_loop(T=8.0, seed=3)
    assert a["mean"] == b["mean"] and a["max"] == b["max"]
    assert np.array_equal(a["final_bias"], b["final_bias"])


# ---------------------------------------------------------------------------
# CLI smoke runs
# ---------------------------------------------------------------------------

def _run(script, args, timeout=60.0):
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    proc = subprocess.run([sys.executable, os.path.join(HERE, script)] + args,
                          capture_output=True, text=True, env=env,
                          timeout=timeout, cwd=HERE)
    return proc


@test
def test_cli_smoke():
    proc = _run("attitude_ekf_demo.py", ["--sim", "--duration", "3", "--no-plot"])
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "attitude error vs truth" in proc.stdout, proc.stdout[-2000:]
    assert "summary" in proc.stdout

    proc = _run("attitude_ekf_demo.py",
                ["--sim", "--duration", "2", "--no-plot", "--no-bias"])
    assert proc.returncode == 0, proc.stderr[-2000:]

    proc = _run("sensor_filter_demo.py", ["--sim", "--duration", "2"])
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "simulation source" in proc.stdout


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def main():
    failures = 0
    t_all = time.monotonic()
    for fn in TESTS:
        t0 = time.monotonic()
        try:
            fn()
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {fn.__name__}: {exc}")
        except Exception as exc:                    # noqa: BLE001 - report and continue
            failures += 1
            print(f"ERROR {fn.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS  {fn.__name__}  ({time.monotonic() - t0:.2f} s)")
    total = time.monotonic() - t_all
    print(f"\n{len(TESTS) - failures}/{len(TESTS)} tests passed in {total:.1f} s")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
