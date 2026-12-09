# Stage 2 — Attitude Estimation Demo (EKF)

> **Status:** implemented and verified 2026-12-09 (`scripts/verify_attitude_ekf.py`,
> 16/16 checks). See [pipeline-plan.md](pipeline-plan.md) for the overall roadmap.

## Context

The assignment: draw a shape in the air with a 6-axis IMU and classify it on a PYNQ board.
The Python pipeline is the proof-of-concept before the FPGA port. This change adds **stage 2:
low-pass filtering + orientation estimation** as a live demo. An EKF fusing accel + gyro
produces the attitude estimate that stage 3 (gravity removal, body-to-world) will consume,
and the `--bias/--no-bias` toggle lets the user compare online bias estimation against the
offline-calibration-only filter that is simpler to port to hardware.

Sensor facts: no magnetometer; frame `[AA 55][ax ay az gx gy gz float32 LE][0D 0A]` at
4 Mbaud. Accel in **g** (+Z up at rest, z ≈ +1 g), gyro in **deg/s**. Gravity makes
roll/pitch observable; **yaw is gyro-integrated only** — accepted drift, stated in the demo.

Decisions confirmed with the user:

- Display: live 3D body-frame cube + rolling roll/pitch/yaw traces.
- Extract shared acquisition code into `scripts/lib_imu.py`; both demos import it.
- Error-state EKF on a unit quaternion + 3 gyro-bias states, with `--bias/--no-bias`.
  Bias off must reduce **exactly** to the quaternion-only 4-state filter.
- Optional pre-filtering with `FilterBank` (default 10 Hz, `--cutoff 0` disables).
- `--sim` mode with physically consistent ground truth and attitude-error reporting.

## Files

| File | Change |
|---|---|
| `scripts/lib_imu.py` | **New.** Move `START1/START2/PAYLOAD/FRAME/NCH`, `make_parser`, `SerialSource`, `SimSource`, `FsEstimator`, `reader_loop` out of `sensor_filter_demo.py`. Add an optional truth hook to `reader_loop`. |
| `scripts/lib_attitude.py` | **New.** Quaternion helpers, `AttitudeEKF`, `AttitudeSimSource` (with ground truth). |
| `scripts/attitude_ekf_demo.py` | **New.** CLI, sources, reader thread, EKF loop, 3D cube + Euler traces + status, summary. |
| `scripts/sensor_filter_demo.py` | Import acquisition symbols from `lib_imu`; delete moved code; behavior identical. |
| `scripts/lib_filter.py` | Unchanged; reused for the pre-filter. |
| `scripts/verify_attitude_ekf.py` | **New (dev-only).** Headless checks; scipy allowed only here, never in runtime modules. |

## `lib_imu.py` extraction

Move the symbols above verbatim, keeping `SimSource` (presentation-only sinusoids) for the
filter demo. Only behavioral change, in `reader_loop`: if the source provides
`take_truths(n)`, attach one truth dict per frame to the queue item, producing
`(t, vals, truth)`; otherwise keep `(t, vals)`. `SerialSource` and old `SimSource` have no
`take_truths`, so the filter demo sees identical behavior (same timestamps, drop policy,
`fs_est.add`). Update `sensor_filter_demo.py` imports, remove now-unused `random`/`struct`,
keep everything else untouched. Verify with its `--sim` smoke run.

## `lib_attitude.py`

### Conventions (must not drift)

- Quaternion `q = [w,x,y,z]`, Hamilton, unit, **body→world**: `v_w = R(q) v_b`.
- World Z up. Accel measures specific force in g; at rest `f_b = R(q)ᵀ ẑ`.
- Bias is additive and subtracted: `ω = radians(gyro_dps) − b`; internal units rad/s.
- Error state, **body-frame right perturbation**: `q_true = q̂ ⊗ exp(δθ/2)`,
  `b_true = b̂ + δb`; `P` is 6×6 over `[δθ, δb]`.
- Euler ZYX = `Rz(yaw) Ry(pitch) Rx(roll)` only for display.

### Quaternion utilities

`quat_mul`, `quat_conj`, `quat_normalize`, `quat_exp` (rotation vector → quaternion, with
small-angle fallback), `quat_log`, `quat_to_rotmat`, `quat_from_euler_zyx`,
`euler_zyx_from_quat` (clamp `asin`), `quat_angle_error_deg` (`2·acos(|dot|)`, clamp),
`skew`.

### `AttitudeEKF` API

```python
AttitudeEKF(estimate_bias=True, gyro_noise_deg_sqrt_s=0.5,
            bias_rw_dps_sqrt_s=0.02, accel_noise_g=0.02,
            accel_gate_tol_g=0.08, accel_gate_gain=50.0,
            accel_reject_chi2=16.0, accel_norm_min=0.2,
            att_init_std_deg=5.0, bias_init_std_dps=0.2, max_dt=0.1)

initialize(q=None, bias_dps=(0,0,0), t=None)
initialize_from_accel(accel_g, bias_dps=(0,0,0), t=None)
predict(gyro_dps, dt)
update(accel_g) -> EKFUpdate(used, reason, mahalanobis, inflate, norm_dev)
step(gyro_dps, accel_g, dt) -> EKFUpdate
quaternion, bias_dps, covariance, rotation_matrix(), euler_deg(), initialized
```

### Prediction

```
ω = radians(gyro_dps) − b
q ← normalize( q ⊗ quat_exp(ω·dt) )          # exact for constant ω
F = I6
F[:3,:3] = I3 − [ω]×·dt + ½[ω]×²·dt²
F[:3,3:] = (−I3 + ½[ω]×·dt)·dt               # only when bias on
Q[:3,:3] = radians(gyro_noise_deg_sqrt_s)²·dt·I3
Q[3:,3:] = radians(bias_rw_dps_sqrt_s)²·dt·I3    # only when bias on
P ← F P Fᵀ + Q ;  P ← ½(P + Pᵀ)
```

The transition was checked numerically against exact quaternion propagation: first-order
terms match to ~1e-4.

### Measurement, Jacobian (finite-difference verified), gating

```
a  = accel_g − accel_bias_g
n  = ‖a‖;  reject if n < accel_norm_min
â  = a / n
h  = Rᵀ ẑ            # = [2(xz−wy), 2(yz+wx), 1−2(x²+y²)]
r  = â − h
H  = [ +[h]× , 0₃ₓ₃ ]
```

**Sign note:** perturbing `q_true = q̂ ⊗ exp(δθ/2)` gives `R_true = R̂ R_δ`, hence
`h_true = R_δᵀ h ≈ h + [h]× δθ` and `∂h/∂δθ = +[h]×`. With `r = â − h` the update Jacobian
is therefore `H = +[h]×`. Verified by finite differences and by closed-loop simulation;
`−[h]×` flips the correction and diverges.

```
dev     = |n − 1|
inflate = 1 + gate_gain · max(0, (dev − gate_tol)/gate_tol)²
R_m     = accel_noise_g² · inflate · I3
S       = H P Hᵀ + R_m
d²      = rᵀ S⁻¹ r ;  skip update if d² > accel_reject_chi2
K       = P Hᵀ S⁻¹
δx      = K r
q ← normalize( q ⊗ quat_exp(δx[:3]) )
b ← b + δx[3:]                                # bias on only
P ← (I−KH)P(I−KH)ᵀ + K R_m Kᵀ ; P ← ½(P+Pᵀ)
```

Normalization by `n` is safe with this `H` because `[h]×δθ ⟂ h`; magnitude only feeds the
gate. The norm gate catches most hand acceleration; the Mahalanobis gate catches direction
disagreement. Neither distinguishes lateral acceleration with `‖a‖ ≈ 1 g` from tilt — a
fundamental limitation without a magnetometer, documented in the demo.

**Observability-constrained gain:** the accelerometer cannot observe rotation about the
measured gravity direction (null space of `H = [h]×`). Tiny yaw/tilt cross-covariances in
`P` otherwise inject spurious yaw corrections that make the attitude spiral under sustained
horizontal acceleration (observed in closed-loop testing: >90° drift at 0.1 g). Project the
attitude rows of the gain onto the observable plane:

```
K[:3, :] ← (I − h hᵀ) K[:3, :]      # h is a unit vector, so h hᵀ is the projector onto h
```

Yaw then stays pure gyro integration and the yaw variance in `P` is untouched by updates
(the Joseph form preserves the `h` direction because `H h = 0` and the projected rows are
`⟂ h`).

### Bias toggle semantics

Keep one 6×6 code path and make bias-off provably invariant:

- init: `P[3:,3:] = 0`; predict: no `F[:3,3:]` coupling, `Q[3:,3:] = 0`;
  update: `H[:,3:] = 0` (true anyway), force `K[3:,:] = 0`, never modify `b`.
- With `P_bb = P_θb = 0`, all bias products are exact zeros, so `q` and `P_θθ` evolve
  exactly as the 4-state quaternion filter using the frozen calibrated bias.
- Optional debug assertion (`debug_checks`): bias-off ⇒ `P[3:,:] == 0` and `b` constant.
- If runtime re-enabling is ever added, reset `P[3:,3:] = σ_b² I` on enable; the constructor
  flag is sufficient for this demo.

### Initialization and Euler

Static mean of filtered accel (minus accel bias), yaw = 0:

```
roll  = atan2(ā_y, ā_z)
pitch = atan2(−ā_x, sqrt(ā_y² + ā_z²))
q0    = quat_from_euler_zyx(roll, pitch, 0)
```

Check: this reproduces `h = ā/‖ā‖`. `b0` = CLI calibrated bias if given, else mean filtered
gyro of the static window (do not pre-subtract bias outside the EKF). `P0 =
diag(att_init_std² I3, bias_init_std² I3)` with the bias block zeroed when off. Warn if the
static window shows motion (gyro spread / `|‖a‖−1|`); a moving init corrupts the prior.

### `AttitudeSimSource` (in this module)

Simulated orientation path with a static start: smoothstep envelope over
`start_delay_s + ramp_s`, then slow sinusoids (default roll 20°@~0.1 Hz, pitch 15°, yaw 30°).
Body rate from central-difference quaternion log (avoids Euler-rate sign mistakes); specific
force `f_b = Rᵀ(a_lin + ẑ)` in g; additive gyro/accel bias and Gaussian noise; frames packed
exactly like the firmware. `take_truths(n)` returns `{t_sim, q, euler_deg, gyro_true_dps,
accel_true_g, bias_*}` for the frames just emitted so truth stays aligned through queue
drops. Defaults: 200 Hz, seed 0, gyro bias ≈ (1, −0.7, 1.5) dps, `--sim-linear` amplitude
for gating tests.

## `attitude_ekf_demo.py`

CLI: positional port (default `/dev/ttyUSB1`), `--baud 4000000`, `--sim`, `--duration`,
`--fs` (0 = estimate; sim default 200), `--cutoff` (10; 0 disables), `--window` (10),
`--bias/--no-bias` (`BooleanOptionalAction`, default on), `--gyro-bias GX GY GZ`,
`--accel-bias`, `--init-time` (1 s static average), EKF tuning (`--q-angle`, `--q-bias`,
`--r-accel`, `--att-p0`, `--bias-p0`, `--gate-tol`, `--gate-gain`, `--gate-chi2`), sim truth
(`--sim-bias-gyro`, `--sim-noise-*`, `--sim-linear`, `--seed`), `--no-plot` for headless runs.

Data flow mirrors the filter demo: reader thread + queue; the main thread drains, applies
`FilterBank` (prime on first sample), runs the EKF per sample, and draws at ≤20 fps. During
the init window accumulate filtered means; then `initialize_from_accel`. Per sample:
`dt = clamp(t − t_prev, 1e-4, max_dt)`, fall back to nominal `1/fs` when non-positive;
`ekf.step(filt_gyro, filt_accel − accel_bias, dt)`. Keep EKF cadence decoupled from drawing.

Figure `GridSpec(3,2, width_ratios=[1.1,1.4])`:

- Left: 3D ortho axis, fixed `±1.2` limits, `set_box_aspect`, one `Line3DCollection` for the
  cube edges (update segments with `V = CUBE @ R.T`), three body-triad `Line3D`, fixed world
  triad, axis off; optional dashed truth cube in sim. No per-frame artist creation, no
  autoscale, no `ax.clear()`.
- Right: shared-x roll/pitch/yaw traces (deg, continuous Euler branch for all three angles,
  two-way auto-fit y-limits), dashed sim-truth overlays, pruning/decimation like `LivePlot`.
  Raw `euler_zyx_from_quat` output is not used directly: it jumps by 180-360 deg when the
  motion crosses pitch = ±90 deg or roll/yaw = ±180 deg even though the cube (drawn from the
  quaternion) is continuous. `euler_zyx_continuous` selects the equivalent branch nearest the
  previously displayed sample, so the traces agree with the cube and stay smooth.
- Status text: fs, bias mode, gate state (`OK` / `INFLATED xN` / `REJECTED`, `|‖a‖−1|`), and
  live attitude error in sim. Suptitle: fs, cutoff, bias ON/OFF.
- On exit print a summary: samples, effective fs, error mean/RMS/max (sim), estimated vs
  true bias (sim, bias on), percent inflated/rejected. Use `time.sleep` instead of
  `plt.pause` under non-interactive backends; honor `--duration`.

## Verification

`verify_attitude_ekf.py` (headless) plus CLI smoke runs:

1. Filter coefficients vs `scipy.signal.butter` for several `(fc, fs)`; max diff < 1e-12,
   1 Hz/10 Hz/20 Hz gains match theory.
2. Numeric Jacobian check: finite-difference `∂h/∂δθ` vs `+[h]×`; finite-difference `F` vs
   `I − [ω]×dt`; assert signs used by the implementation.
3. Sim physical consistency: integrate true gyro with the same exponential map and compare
   with analytic truth (< 0.2° over 10 s, Euler-integration floor); at rest
   `accel_true ≈ Rᵀẑ`.
4. Static convergence (sim): bias on with static startup mean → roll/pitch error < 0.5°,
   x/y bias within 0.1 dps (z bias unobservable while flat — do not assert).
5. Slow rotation (sim, 30 s): RMS attitude error < 2°, max < 6° with defaults.
6. Bias on/off: (a) bias-off invariance (`P[3:,:] == 0`, `b` constant); (b) truth bias
   (1, −0.7, 0) dps with zero prior → x/y bias observable, bias-on mean error lower than
   bias-off; (c) truth bias (0, 0, 2) dps → yaw bias is **unobservable without a
   magnetometer**, both modes drift the same amount and `b_z` stays near zero.
7. Gating: `--sim-linear 0.5` g, compare gate defaults vs effectively disabled; gate-on
   mean error < 50 % of gate-off, with significant rejected/inflated fractions.
8. CLI smoke under Agg: attitude demo `--sim --duration 3 --no-plot` (with and without
   `--no-bias`), filter demo `--sim --duration 2`; exit status and summary text. (The live
   demo's wall-clock timing makes exact summary equality unreproducible; determinism is
   asserted on the offline simulator with a fixed seed instead.)
9. Real-board smoke: still board → roll/pitch stable; slow 90° tilts track; `--no-bias` vs
   `--bias` comparison visible.
10. Euler trace continuity: a smooth quaternion path crossing pitch = 90° and yaw = ±180°
    makes the raw extraction jump by 180-360° in one sample; `euler_zyx_continuous` must keep
    the displayed trace under 3° per sample while reconstructing the same rotation as the cube.
11. Trace scaling: after feeding ±20/±15/±30° motion, every trace axis must contain its data
    and span less than 3× the data span (regression for the empty-axis default range).

## Implementation order

1. `lib_imu.py` extraction + `sensor_filter_demo.py` import update + filter-demo smoke test.
2. `lib_attitude.py`: quaternion utilities → `AttitudeEKF` → numeric Jacobian/F checks →
   `AttitudeSimSource`.
3. `attitude_ekf_demo.py`: headless path (`--no-plot`) first, validate against sim truth,
   then the matplotlib view.
4. `verify_attitude_ekf.py`; tune defaults; record example commands in docstrings.

## Risks / gotchas

- Yaw (and bias along gravity) unobservable; yaw drift is expected and must be labelled.
- Accel contamination during strokes: gating helps but cannot separate lateral accel with
  `‖a‖ ≈ 1 g` from tilt; show gate statistics rather than hiding them.
- LPF adds ~22 ms group delay and colors the noise; `Q/R` defaults tuned to post-filter
  signals, `--cutoff 0` as reference.
- Matplotlib 3D cost: fixed artists/limits, ortho, no autoscale; EKF cadence independent of
  frame rate.
- Matplotlib line updates: `Line2D.set_data` does not update the axes data limits, so
  autoscaling never sees live traces. The view fits the y-limits explicitly from the visible
  window (grow at 1.15× the peak, shrink below 3/4 of the span, floors 5/5/10°).
- Euler singularities near pitch ±90°: clamp `asin`; display via `euler_zyx_continuous`
  (nearest equivalent branch), never the raw extraction; cube is authoritative.
- First-batch zero-span timestamps: clamp `dt`, nominal `1/fs` fallback.
- Sign/unit traps: dps→rad/s only inside the EKF; `h = Rᵀẑ` not `Rẑ`; bias subtracted;
  `H = +[h]×` for `r = â − h`.
