"""Wind fields used by the challenges.

A wind field is any callable ``wind(pos_world, t) -> (3,) array`` (m/s, world
frame) that can be passed to :class:`ornizoo.sim.Simulation`. The engine
evaluates it at the centre of mass on EVERY physics step (about 1-3 kHz), so
these classes precompute everything they can and keep ``__call__`` down to a
few floating-point operations.

* :class:`GustField` -- spatially uniform, seeded turbulence whose intensity
  ramps up after a calm period (``gust`` challenge).
* :class:`RibbonUpdraft` -- a meandering band of rising air along +x
  (``soaring`` challenge).
"""

from __future__ import annotations

import math

import numpy as np

_ZERO = np.zeros(3)
_ZERO.flags.writeable = False   # shared by every calm-air call; nobody may modify it


class GustField:
    """Spatially uniform turbulence with a linearly ramping intensity.

    The unit signal is a sum of ``n_modes`` sinusoids::

        u(t) = sum_k  a_k * d_k * sin(2 pi f_k t + phi_k)

    with, drawn from ``np.random.default_rng(seed)``:

    * f_k  frequencies, log-uniform in [f_min, f_max] Hz,
    * d_k  directions, uniform on the unit sphere (fully 3D),
    * phi_k phases, uniform in [0, 2 pi),
    * a_k  amplitudes proportional to f_k^(-5/6) (slow modes dominate, as in
      atmospheric turbulence).

    ``u`` is then scaled so that max |u(t)| over ``0 <= t <= duration`` (sampled
    every 5 ms) is exactly 1. The wind is::

        wind(t) = I(t) * u(t),   I(t) = ramp * max(0, t - calm_time)   [m/s]

    so its peak magnitude around time t is about I(t). Position is ignored.
    """

    def __init__(self, seed: int, calm_time: float = 5.0, ramp: float = 0.25,
                 duration: float = 65.0, n_modes: int = 8,
                 f_min: float = 0.2, f_max: float = 3.0):
        rng = np.random.default_rng(seed)
        freqs = np.exp(rng.uniform(math.log(f_min), math.log(f_max), n_modes))
        dirs = rng.normal(size=(n_modes, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        phases = rng.uniform(0.0, 2.0 * math.pi, n_modes)
        amps = freqs ** (-5.0 / 6.0)

        self.calm_time = float(calm_time)
        self.ramp = float(ramp)
        self.omega = 2.0 * math.pi * freqs
        self.phases = phases
        modes = amps[:, None] * dirs                         # (n_modes, 3)
        t = np.arange(0.0, duration + 1e-9, 0.005)
        peak = np.linalg.norm(np.sin(np.outer(t, self.omega) + phases) @ modes, axis=1).max()
        self.modes = modes / peak                            # unit-peak signal
        # Plain-float copy for __call__: with only 8 modes a Python loop over
        # math.sin is ~3x faster than numpy's per-call overhead.
        self._rows = [tuple(float(v) for v in (w, p, *m))
                      for w, p, m in zip(self.omega, self.phases, self.modes)]

    def intensity(self, t: float) -> float:
        """Nominal intensity I(t) in m/s."""
        return self.ramp * (t - self.calm_time) if t > self.calm_time else 0.0

    def unit(self, t: float) -> np.ndarray:
        """The normalised signal u(t) (peak magnitude 1)."""
        return np.sin(self.omega * t + self.phases) @ self.modes

    def __call__(self, pos, t: float) -> np.ndarray:
        if t <= self.calm_time:
            return _ZERO
        x = y = z = 0.0
        sin = math.sin
        for w, p, ax, ay, az in self._rows:
            s = sin(w * t + p)
            x += s * ax
            y += s * ay
            z += s * az
        i = self.ramp * (t - self.calm_time)
        return np.array((i * x, i * y, i * z))


class RibbonUpdraft:
    """A meandering ribbon of rising air along +x; still air elsewhere.

    Centreline ``y_c(x) = amplitude * sin(2 pi x / wavelength)``; vertical
    wind ``w = peak * exp(-((y - y_c(x)) / width)^2)``. No horizontal wind,
    and ``w`` does not depend on altitude or time.
    """

    def __init__(self, amplitude: float = 15.0, wavelength: float = 200.0,
                 width: float = 8.0, peak: float = 2.5):
        self.amplitude = float(amplitude)
        self.wavelength = float(wavelength)
        self.width = float(width)
        self.peak = float(peak)
        self._k = 2.0 * math.pi / self.wavelength

    @classmethod
    def from_dict(cls, ridge: dict) -> "RibbonUpdraft":
        """Build from the ``task["ridge"]`` dict of the soaring challenge."""
        return cls(ridge["amplitude"], ridge["wavelength"], ridge["width"], ridge["peak"])

    def to_dict(self) -> dict:
        return {"amplitude": self.amplitude, "wavelength": self.wavelength,
                "width": self.width, "peak": self.peak}

    def centreline(self, x: float) -> float:
        """y of the ribbon's centre (strongest lift) at ``x``."""
        return self.amplitude * math.sin(self._k * x)

    def updraft(self, x: float, y: float) -> float:
        """Vertical wind speed (m/s) at ``(x, y)``."""
        d = (y - self.amplitude * math.sin(self._k * x)) / self.width
        return self.peak * math.exp(-d * d)

    def __call__(self, pos, t: float) -> np.ndarray:
        x, y = float(pos[0]), float(pos[1])
        d = (y - self.amplitude * math.sin(self._k * x)) / self.width
        return np.array((0.0, 0.0, self.peak * math.exp(-d * d)))
