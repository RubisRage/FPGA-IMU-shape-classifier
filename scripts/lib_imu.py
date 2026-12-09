"""Shared IMU acquisition: serial frame protocol, sources, reader thread.

Frame format (little-endian)::

    [0xAA 0x55] [ax ay az gx gy gz as 6 x float32] [0x0D 0x0A]

Accelerometer in g, gyroscope in deg/s.  The module provides:

* :func:`make_parser` -- byte-stream parser with resynchronisation.
* :class:`SerialSource` / :class:`SimSource` -- ``read() -> bytes`` sources.
* :class:`FsEstimator` -- sample-rate estimate from timestamps.
* :func:`reader_loop` -- background thread feeding timestamped samples.

Sources may optionally expose ``take_truths(n)``; ``reader_loop`` then
attaches one truth object per sample, i.e. queue items become
``(t, vals, truth)`` instead of ``(t, vals)``.  Serial sources never do.
"""

import math
import queue
import random
import struct
import time

START1, START2 = 0xAA, 0x55
PAYLOAD = 24
FRAME = 2 + PAYLOAD + 2
NCH = 6


def make_parser():
    """Build a byte-stream parser returning lists of 6-tuples.

    Resynchronises on AA 55 and validates the CRLF trailer, exactly like
    the parser in ``imu_calibration.py``.
    """
    buf = bytearray()

    def step(chunk):
        nonlocal buf
        out = []
        buf += chunk
        while True:
            i = buf.find(bytes((START1, START2)))
            if i < 0:
                if len(buf) > 1:
                    del buf[:-1]
                break
            if len(buf) - i < FRAME:
                if i:
                    del buf[:i]
                break
            if buf[i + FRAME - 2] != 0x0D or buf[i + FRAME - 1] != 0x0A:
                del buf[:i + 1]                 # false sync, drop one byte
                continue
            out.append(struct.unpack_from("<6f", buf, i + 2))
            del buf[:i + FRAME]
        return out

    return step


class SerialSource:
    def __init__(self, port, baud):
        import serial

        self._ser = serial.Serial(port, baud, timeout=0.1)
        time.sleep(0.2)
        self._ser.reset_input_buffer()

    def read(self):
        return self._ser.read(self._ser.in_waiting or 1)

    def close(self):
        self._ser.close()


class SimSource:
    """Synthetic 6-axis signal, packetised exactly like the firmware."""

    def __init__(self, fs=200.0):
        self.fs = fs
        self._t0 = time.monotonic()
        self._n = 0

    def read(self):
        time.sleep(0.02)
        target = int((time.monotonic() - self._t0) * self.fs)
        out = bytearray()
        while self._n < target and len(out) < 40 * FRAME:
            out += self._frame(self._n / self.fs)
            self._n += 1
        return bytes(out)

    @staticmethod
    def _frame(t):
        w = 2.0 * math.pi
        vals = (
            0.30 * math.sin(w * 1.5 * t) + random.gauss(0.0, 0.010),
            0.20 * math.sin(w * 0.9 * t + 1.0) + random.gauss(0.0, 0.010),
            1.00 + 0.10 * math.sin(w * 2.5 * t) + random.gauss(0.0, 0.010),
            40.0 * math.sin(w * 0.7 * t) + random.gauss(0.0, 0.5),
            30.0 * math.sin(w * 1.1 * t + 0.5) + random.gauss(0.0, 0.5),
            50.0 * math.sin(w * 0.5 * t) + random.gauss(0.0, 0.5),
        )
        return struct.pack("<2s6f2s", bytes((START1, START2)), *vals, b"\r\n")

    def close(self):
        pass


class FsEstimator:
    """Estimate the sample rate from timestamps in ~0.5 s windows."""

    def __init__(self):
        self.value = 0.0
        self._t = None
        self._n = 0

    def add(self, t, n):
        if self._t is None:
            self._t = t
        self._n += n
        dt = t - self._t
        if dt >= 0.5:
            inst = self._n / dt
            self.value = inst if self.value == 0.0 else 0.6 * self.value + 0.4 * inst
            self._t = t
            self._n = 0


def reader_loop(source, q, stop, fs_est):
    parser = make_parser()
    take_truths = getattr(source, "take_truths", None)
    t_prev = None
    while not stop.is_set():
        chunk = source.read()
        if not chunk:
            continue
        frames = parser(chunk)
        if not frames:
            continue
        truths = take_truths(len(frames)) if take_truths else None
        if truths is not None and len(truths) != len(frames):
            truths = None
        t_now = time.monotonic()
        if t_prev is None:
            t_prev = t_now
        # Spread this batch's frames evenly over the interval since the
        # previous batch so timestamps are usable for the time axis.
        span = t_now - t_prev
        k = len(frames)
        for i, vals in enumerate(frames):
            t = t_prev + span * (i + 1) / k
            item = (t, vals) if truths is None else (t, vals, truths[i])
            try:
                q.put_nowait(item)
            except queue.Full:                 # keep the UI current
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                q.put_nowait(item)
        t_prev = t_now
        fs_est.add(t_now, k)
