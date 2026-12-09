"""Reusable filtering blocks for the IMU shape-drawing pipeline.

First used by the live filter demo (``sensor_filter_demo.py``), kept in a
separate module so later stages -- position integration, gravity removal,
projection -- filter their inputs with exactly the same structure.

Everything is plain Python floats, so the coefficients map directly onto
a fixed-point FPGA implementation.

Provided:

* :class:`Biquad` -- single 2nd-order Butterworth low-pass section
  (bilinear transform, prewarped, direct form II transposed).
* :class:`FilterBank` -- one independent ``Biquad`` per channel, with
  retuning when the sample-rate estimate changes.
"""

import math


class Biquad:
    """2nd-order Butterworth low-pass via the bilinear transform.

    Direct form II transposed; ``set_coeffs`` can be called again without
    losing the internal state (used when the sample-rate estimate moves).
    """

    def __init__(self, fc, fs):
        self.set_coeffs(fc, fs)
        self.reset()

    def set_coeffs(self, fc, fs):
        fc = min(fc, 0.45 * fs)                # keep the prewarp finite
        k = math.tan(math.pi * fc / fs)
        sqrt2 = math.sqrt(2.0)
        norm = 1.0 / (1.0 + sqrt2 * k + k * k)
        self.b0 = k * k * norm
        self.b1 = 2.0 * self.b0
        self.b2 = self.b0
        self.a1 = 2.0 * (k * k - 1.0) * norm
        self.a2 = (1.0 - sqrt2 * k + k * k) * norm
        self.fc, self.fs = fc, fs

    def reset(self, x0=None):
        """Clear the state, optionally to the steady state for input x0."""
        if x0 is None:
            self.d1 = self.d2 = 0.0
        else:
            self.d1 = (1.0 - self.b0) * x0
            self.d2 = (self.b2 - self.a2) * x0

    def __call__(self, x):
        y = self.b0 * x + self.d1
        self.d1 = self.b1 * x - self.a1 * y + self.d2
        self.d2 = self.b2 * x - self.a2 * y
        return y


class FilterBank:
    """One independent low-pass filter per channel.

    ``__call__`` maps a tuple of raw samples to a tuple of filtered
    samples; ``reset`` primes every channel to its first value so there
    is no startup transient.  ``set_fs`` retunes the coefficients in
    place when the measured sample rate drifts away from the value the
    filters were designed for.
    """

    def __init__(self, cutoff, fs, nch=3):
        self.cutoff = cutoff
        self.fs = fs
        self.nch = nch
        self._filters = [Biquad(cutoff, fs) for _ in range(nch)]

    def set_fs(self, fs):
        """Retune for a new sample rate; filter state is preserved.

        Returns True when the coefficients were recomputed, False when
        the change was below the 2 % dead band.
        """
        fs = min(max(fs, 10.0), 5000.0)
        if abs(fs - self.fs) / self.fs <= 0.02:
            return False
        self.fs = fs
        for f in self._filters:
            f.set_coeffs(self.cutoff, fs)
        return True

    def reset(self, values=None):
        if values is None:
            for f in self._filters:
                f.reset()
        else:
            for f, x0 in zip(self._filters, values):
                f.reset(x0)

    def __call__(self, values):
        return tuple(f(x) for f, x in zip(self._filters, values))
