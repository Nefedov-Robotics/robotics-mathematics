"""Near-minimum time law for y = 3x log(x/5), from rest to rest, in SI."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad


A, B, END = 3.0, 5.0, 4.0
V_MAX, AT_MAX, AN_MAX = 3.0, 2.0, 3.0


def slope(x):
    return A * (np.log(x / B) + 1)


def arc_factor(x):
    return np.hypot(1, slope(x))


def curvature(x):
    return (A / x) / arc_factor(x)**3


def path_grid(n):
    """Refine near zero. The first arc length has an integrable singularity."""
    x = END * np.linspace(0, 1, n + 1)**2
    dx = np.diff(x)
    z, weights = np.polynomial.legendre.leggauss(10)
    nodes = x[:-1, None] + dx[:, None] * (1 + z) / 2
    ds = dx / 2 * (arc_factor(nodes) @ weights)
    ds[0] = quad(arc_factor, 0, x[1], epsabs=1e-16)[0]
    return x, ds, np.r_[np.inf, curvature(x[1:])]


def envelope(limit, ds):
    """Largest nodal squared speeds attainable in both directions."""
    w = limit.copy()
    w[0] = w[-1] = 0.0
    for i in range(len(ds)):
        w[i + 1] = min(w[i + 1], w[i] + 2 * AT_MAX * ds[i])
    for i in range(len(ds) - 1, -1, -1):
        w[i] = min(w[i], w[i + 1] + 2 * AT_MAX * ds[i])
    return w


def conservative_caps(x, k):
    """Bound each interval, including extrema between sample points."""
    peak = np.maximum(k[:-1], k[1:])
    # At a stationary curvature, p = y' satisfies p² + 3Ap + 1 = 0.
    for p in np.roots([1, 3 * A, 1]):
        xm = B * np.exp(p / A - 1)
        if 0 < xm < END:
            j = np.searchsorted(x, xm) - 1
            peak[j] = max(peak[j], curvature(xm))
    cap = np.minimum(V_MAX**2, AN_MAX / peak)
    cap[0] = V_MAX**2  # The first interval has its own analytical bound.
    return np.r_[0.0, np.minimum(cap[:-1], cap[1:]), 0.0], peak


@dataclass
class Motion:
    x: np.ndarray
    y: np.ndarray
    s: np.ndarray
    time: np.ndarray
    speed: np.ndarray
    tangential: np.ndarray
    normal: np.ndarray
    normal_bound: float
    lower_time: float


def plan(n=16000):
    """Return a feasible profile and a relaxed lower bound on duration."""
    if not isinstance(n, (int, np.integer)) or n < 32:
        raise ValueError("Use an integer number of intervals, at least 32.")
    x, ds, k = path_grid(n)
    caps, peak = conservative_caps(x, k)
    w = envelope(caps, ds)
    speed = np.sqrt(w)
    dt = 2 * ds / (speed[:-1] + speed[1:])
    tangential = np.diff(w) / (2 * ds)
    normal = np.r_[0.0, k[1:] * w[1:]]

    # At x=0, kappa diverges but v² <= 2 a_t s. Bound the product directly.
    p0 = -slope(x[1])
    first = 2 * AT_MAX * A * (1 + A + p0) / (1 + p0**2)**1.5
    rest = np.max(np.maximum(w[1:-1], w[2:]) * peak[1:])
    bound = max(first, rest)
    if p0 < 1 or bound > AN_MAX + 1e-9:
        raise ArithmeticError("Normal acceleration bound failed.")

    # Relax curvature constraints between samples. The fastest local profile
    # consists of two ramps meeting at the peak squared speed below.
    b = envelope(np.minimum(V_MAX**2, AN_MAX / k), ds)
    height = (b[:-1] + b[1:]) / 2 + AT_MAX * ds
    lower = np.sum(2 * np.sqrt(height) - np.sqrt(b[:-1]) - np.sqrt(b[1:]))
    y = np.r_[0.0, A * x[1:] * np.log(x[1:] / B)]
    return Motion(x, y, np.r_[0, np.cumsum(ds)], np.r_[0, np.cumsum(dt)],
                  speed, tangential, normal, float(bound), float(lower / AT_MAX))
