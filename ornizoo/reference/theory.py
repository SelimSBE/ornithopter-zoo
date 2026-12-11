"""Exact linear unsteady thin-aerofoil theory, numpy only (no scipy): the
references the discrete-vortex solver (``dvm.py``) is verified against.

* Bessel functions J0, J1, Y0, Y1 of real argument: power series below
  x = 12, Hankel asymptotic expansions above (checked by the Wronskian
  J1 Y0 - J0 Y1 = 2 / (pi x) to 1e-10 in the tests);
* Theodorsen's function C(k) = H1(k) / (H1(k) + i H0(k)), H = J - i Y
  (Theodorsen 1935, NACA Report 496);
* Wagner's indicial lift function phi(s), s in semichords, by Fourier
  inversion of C(k): phi(s) = 1/2 + (2/pi) int_0^inf (F(k) - 1/2) sin(k s) / k dk,
  F = Re C (e.g. Bisplinghoff, Ashley & Halfman 1955, Aeroelasticity, ch. 5;
  textbook result, from memory, not re-checked; it is verified here by its
  limits phi(0) = 1/2, phi(inf) = 1);
* Theodorsen's lift for harmonic pitch and plunge of a flat plate.
"""

from __future__ import annotations

import math

import numpy as np

EULER_GAMMA = 0.5772156649015329


def _series_j(n: int, x):
    """J_n(x), n = 0 or 1, power series (x <= 12)."""
    h = 0.5 * x
    term = h ** n / math.factorial(n)
    out = term.copy()
    for m in range(1, 60):
        term = -term * h * h / (m * (m + n))
        out = out + term
    return out


def _series_y(n: int, x, j):
    """Y_n(x), n = 0 or 1, power series (x <= 12), given J_n(x)."""
    h = 0.5 * x
    lg = np.log(h) + EULER_GAMMA
    if n == 0:
        # Y0 = (2/pi)(ln(x/2) + gamma) J0 + (2/pi) sum_{m>=1} (-1)^(m+1) H_m (x/2)^(2m) / (m!)^2
        term = np.ones_like(x)
        hm = 0.0
        s = np.zeros_like(x)
        for m in range(1, 60):
            term = -term * h * h / (m * m)
            hm += 1.0 / m
            s = s - term * hm
        return (2.0 / math.pi) * (lg * j + s)
    # Y1 = (2/pi)(ln(x/2) + gamma) J1 - 2/(pi x)
    #      - (1/pi) sum_{m>=0} (-1)^m (H_m + H_{m+1}) (x/2)^(2m+1) / (m! (m+1)!)
    term = h.copy()
    hm, hm1 = 0.0, 1.0
    s = term * (hm + hm1)
    for m in range(1, 60):
        term = -term * h * h / (m * (m + 1))
        hm += 1.0 / m
        hm1 += 1.0 / (m + 1)
        s = s + term * (hm + hm1)
    return (2.0 / math.pi) * lg * j - 2.0 / (math.pi * x) - s / math.pi


def _asymptotic(n: int, x):
    """J_n, Y_n (n = 0, 1) by Hankel's asymptotic expansion (x >= 12)."""
    mu = 4.0 * n * n
    p = np.ones_like(x)
    q = np.zeros_like(x)
    term = np.ones_like(x)
    for k in range(1, 30):
        term = term * (mu - (2 * k - 1) ** 2) / (k * 8.0 * x)
        if k % 2 == 1:
            q = q + (term if (k // 2) % 2 == 0 else -term)
        else:
            p = p + (-term if (k // 2) % 2 == 1 else term)
    w = x - (0.5 * n + 0.25) * math.pi
    amp = np.sqrt(2.0 / (math.pi * x))
    return amp * (p * np.cos(w) - q * np.sin(w)), amp * (p * np.sin(w) + q * np.cos(w))


def bessel_jy(n: int, x):
    """(J_n(x), Y_n(x)) for n in {0, 1} and x > 0 (array)."""
    x = np.atleast_1d(np.asarray(x, float))
    j = np.empty_like(x)
    y = np.empty_like(x)
    lo = x < 12.0
    if lo.any():
        xl = x[lo]
        jl = _series_j(n, xl)
        j[lo] = jl
        y[lo] = _series_y(n, xl, jl)
    if (~lo).any():
        j[~lo], y[~lo] = _asymptotic(n, x[~lo])
    return j, y


def theodorsen(k):
    """Theodorsen's function C(k) (complex array), reduced frequency
    k = omega b / U > 0, b the semichord."""
    k = np.atleast_1d(np.asarray(k, float))
    j0, y0 = bessel_jy(0, k)
    j1, y1 = bessel_jy(1, k)
    h0 = j0 - 1j * y0
    h1 = j1 - 1j * y1
    return h1 / (h1 + 1j * h0)


def wagner(s):
    """Wagner's function phi(s) (lift after a step change of angle of
    attack over its steady value; s = distance travelled in semichords)."""
    s = np.atleast_1d(np.asarray(s, float))
    # F(k) - 1/2 ~ 1/(16 k^2)... decays fast; F(k) -> 1 + O(k ln k) at 0.
    k = np.concatenate((np.linspace(1e-6, 2.0, 40001), np.linspace(2.0, 60.0, 29001)[1:]))
    g = (theodorsen(k).real - 0.5) / k
    tail = 1.0 / (16.0 * 60.0 ** 2)           # int_60^inf (F - 1/2)/k sin ~ negligible
    out = np.empty_like(s)
    for i, si in enumerate(s):
        out[i] = 0.5 + (2.0 / math.pi) * np.trapezoid(g * np.sin(k * si), k)
    del tail
    return out


def theodorsen_lift(k, h_amp=0.0, a_amp=0.0, phase=0.0, a=-0.5, U=1.0, b=0.5, rho=1.0):
    """Complex amplitude of the lift (per unit span, up positive) of a flat
    plate in harmonic motion exp(i omega t), omega = k U / b:
    heave h(t) = h_amp exp(i omega t) (UP positive), pitch
    alpha(t) = a_amp exp(i (omega t + phase)) (nose up), pitch axis at a b
    behind the mid-chord (a = -1/2: quarter chord). Theodorsen (1935):
    L = pi rho b^2 (hdd + U alphad - b a alphadd)
        + 2 pi rho U b C(k) (hd + U alpha + b (1/2 - a) alphad),
    with h positive DOWN in that convention."""
    w = k * U / b
    h = -h_amp + 0j                     # Theodorsen's h is positive down
    al = a_amp * np.exp(1j * phase)
    hd, hdd = 1j * w * h, -w * w * h
    ad, add = 1j * w * al, -w * w * al
    c = theodorsen(k)[0]
    return (math.pi * rho * b * b * (hdd + U * ad - b * a * add)
            + 2.0 * math.pi * rho * U * b * c * (hd + U * al + b * (0.5 - a) * ad))


__all__ = ["bessel_jy", "theodorsen", "wagner", "theodorsen_lift"]
