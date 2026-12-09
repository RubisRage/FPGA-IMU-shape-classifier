#!/usr/bin/env python3
"""Live IMU front end with a low-pass filter (stage 2 of the pipeline).

Reads the same serial frame format as ``imu_simple_log.py``::

    [0xAA 0x55] [ax ay az gx gy gz, 6 x float32 LE] [0x0D 0x0A]

Each of the six channels is passed through its own 2nd-order Butterworth
low-pass filter (default cutoff 10 Hz) and shows raw vs filtered data in
a live 3 x 2 plot (accelerometer left, gyroscope right).  The sample rate
is estimated from the incoming stream unless ``--fs`` is given, and the
filter coefficients follow the estimate.

Accelerations are labelled ``g`` and angular rates ``dps``, as assumed by
``imu_simple_log.py``.  The filters themselves live in ``lib_filter.py``
and the acquisition code in ``lib_imu.py``, so later pipeline stages can
reuse them.

Examples::

    python sensor_filter_demo.py                    # /dev/ttyUSB1, 4 Mbaud
    python sensor_filter_demo.py /dev/ttyUSB0 --cutoff 5 --window 20
    python sensor_filter_demo.py --sim              # synthetic data, no board
"""

import argparse
import math
import queue
import threading
import time
from collections import deque

import matplotlib.pyplot as plt
import numpy as np

from lib_filter import FilterBank
from lib_imu import (NCH, FsEstimator, SerialSource, SimSource,
                     reader_loop)

CH_NAMES = ("Accel X", "Accel Y", "Accel Z", "Gyro X", "Gyro Y", "Gyro Z")
CH_UNITS = ("g", "g", "g", "dps", "dps", "dps")
CH_COLORS = ("tab:red", "tab:green", "tab:blue") * 2
Y_FLOOR = (1.0, 1.0, 1.0, 25.0, 25.0, 25.0)
Y_INIT = (2.0, 2.0, 2.0, 100.0, 100.0, 100.0)

MAX_PLOT_POINTS = 1200
REDRAW_INTERVAL = 0.05          # s between plot redraws (~20 fps)


def _nice_limit(v):
    """Round v up to 1, 2, 5 x 10^k."""
    if v <= 0.0:
        return 1.0
    base = 10.0 ** math.floor(math.log10(v))
    for m in (1.0, 2.0, 5.0, 10.0):
        if v <= m * base:
            return m * base
    return 10.0 * base


def _decimate(t, y):
    step = max(1, len(t) // MAX_PLOT_POINTS)
    if step == 1:
        return t, y
    return np.append(t[::step], t[-1]), np.append(y[::step], y[-1])


class LivePlot:
    def __init__(self, cutoff, fs0, window, fs_fixed):
        self.cutoff = cutoff
        self.window = window
        self.fs_fixed = fs_fixed
        self.bank = FilterBank(cutoff, fs0, NCH)
        self.primed = False
        self.raw = [deque() for _ in range(NCH)]
        self.filt = [deque() for _ in range(NCH)]
        self.t_start = None
        self.ylim = list(Y_INIT)
        self._build()

    def _build(self):
        self.fig, axes = plt.subplots(3, 2, sharex=True, figsize=(11, 7))
        self.fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.06,
                                 hspace=0.25, wspace=0.15)
        # Left column = accelerometer, right column = gyroscope.
        self.ax_list = list(axes[:, 0]) + list(axes[:, 1])
        self.lines_raw, self.lines_filt = [], []
        for ch, ax in enumerate(self.ax_list):
            raw, = ax.plot([], [], color="0.6", lw=0.8, alpha=0.6,
                           label="raw")
            filt, = ax.plot([], [], color=CH_COLORS[ch], lw=1.5,
                            label="filtered")
            ax.set_title(CH_NAMES[ch], fontsize=10)
            ax.set_ylabel(CH_UNITS[ch], fontsize=9)
            ax.set_ylim(-Y_INIT[ch], Y_INIT[ch])
            ax.grid(True, alpha=0.3)
            if ch in (0, 3):
                ax.legend(loc="upper right", fontsize=7)
            self.lines_raw.append(raw)
            self.lines_filt.append(filt)
        self.suptitle = self.fig.suptitle(
            f"IMU low-pass demo  |  2nd-order Butterworth, cutoff "
            f"{self.cutoff:g} Hz")
        try:
            self.fig.canvas.manager.set_window_title("IMU filter demo")
        except AttributeError:
            pass

    def feed(self, items):
        if not items:
            return
        if not self.primed:
            self.bank.reset(items[0][1])
            self.primed = True
        for t, vals in items:
            if self.t_start is None:
                self.t_start = t
            filtered = self.bank(vals)
            for ch in range(NCH):
                self.raw[ch].append((t, vals[ch]))
                self.filt[ch].append((t, filtered[ch]))
        self._prune(items[-1][0])

    def _prune(self, t_now):
        t_lo = t_now - 1.2 * self.window
        for ch in range(NCH):
            for dq in (self.raw[ch], self.filt[ch]):
                while dq and dq[0][0] < t_lo:
                    dq.popleft()

    def maybe_update_fs(self, fs_est):
        if self.fs_fixed or fs_est <= 0.0:
            return
        self.bank.set_fs(fs_est)

    def draw(self, fs_display):
        if self.t_start is None or not self.raw[0]:
            return
        t_now = self.raw[0][-1][0] - self.t_start
        left = max(0.0, t_now - self.window)
        right = max(self.window, t_now)
        for ch, ax in enumerate(self.ax_list):
            ymax = 0.0
            for dq, line in ((self.raw[ch], self.lines_raw[ch]),
                             (self.filt[ch], self.lines_filt[ch])):
                data = np.asarray(dq, dtype=float)
                if data.size == 0:
                    continue
                t = data[:, 0] - self.t_start
                y = data[:, 1]
                m = t >= left
                t, y = _decimate(t[m], y[m])
                line.set_data(t, y)
                if y.size:
                    ymax = max(ymax, float(np.max(np.abs(y))))
            if ymax * 1.15 > self.ylim[ch]:
                self.ylim[ch] = _nice_limit(ymax * 1.2)
                ax.set_ylim(-self.ylim[ch], self.ylim[ch])
            elif t_now > self.window and ymax * 4.0 < self.ylim[ch]:
                self.ylim[ch] = _nice_limit(max(ymax * 1.5, Y_FLOOR[ch]))
                ax.set_ylim(-self.ylim[ch], self.ylim[ch])
            ax.set_xlim(left, right)
        self.suptitle.set_text(
            f"IMU low-pass demo  |  2nd-order Butterworth, cutoff "
            f"{self.cutoff:g} Hz  |  fs = {fs_display:.0f} Hz")
        self.fig.canvas.draw_idle()


def parse_args():
    p = argparse.ArgumentParser(
        description="Live 6-channel IMU plot with a low-pass filter.")
    p.add_argument("port", nargs="?", default="/dev/ttyUSB1",
                   help="serial port (default /dev/ttyUSB1)")
    p.add_argument("--baud", type=int, default=4_000_000,
                   help="baud rate (default 4000000)")
    p.add_argument("--cutoff", type=float, default=10.0,
                   help="low-pass cutoff in Hz (default 10)")
    p.add_argument("--fs", type=float, default=0.0,
                   help="fixed sample rate in Hz; 0 = estimate from stream")
    p.add_argument("--window", type=float, default=10.0,
                   help="plot time window in s (default 10)")
    p.add_argument("--sim", action="store_true",
                   help="synthetic data instead of the serial port")
    p.add_argument("--duration", type=float, default=0.0,
                   help="stop after N seconds (0 = until the window closes)")
    return p.parse_args()


def main():
    args = parse_args()
    fs_fixed = args.fs > 0.0
    fs0 = args.fs if fs_fixed else 500.0

    if args.sim:
        source = SimSource(args.fs if fs_fixed else 200.0)
        print(f"simulation source @ {source.fs:.0f} Hz")
    else:
        source = SerialSource(args.port, args.baud)
        print(f"opened {args.port} @ {args.baud} baud")

    q = queue.Queue(maxsize=100_000)
    fs_est = FsEstimator()
    stop = threading.Event()
    th = threading.Thread(target=reader_loop,
                          args=(source, q, stop, fs_est), daemon=True)
    th.start()

    plot = LivePlot(args.cutoff, fs0, args.window, fs_fixed)
    t_start = time.monotonic()
    t_last_draw = 0.0
    try:
        while plt.fignum_exists(plot.fig.number):
            items = []
            try:
                while len(items) < 50_000:
                    items.append(q.get_nowait())
            except queue.Empty:
                pass
            plot.feed(items)
            plot.maybe_update_fs(fs_est.value)
            now = time.monotonic()
            if now - t_last_draw >= REDRAW_INTERVAL:
                fs_display = fs_est.value if fs_est.value > 0.0 else fs0
                plot.draw(fs_display)
                t_last_draw = now
            plt.pause(0.01)
            if args.duration > 0.0 and now - t_start >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        th.join(timeout=1.0)
        source.close()
        plt.close(plot.fig)


if __name__ == "__main__":
    main()
