"""Median-preserving probability recalibration on reserved mock plates.
A separate Gaussian kernel is allowed for comparisons to other observations.
"""

import numpy as np

from . import model22 as m

BINS = np.r_[0.0, 0.025, 0.05, np.arange(0.1, 0.91, 0.05), 0.95, 0.975, 1.0].round(4)
NAMES = ("identity", "global", "scale", "location", "joint")


def groups(p, name):
    # Only functions of the forecast, never labels or external estimates.
    if name == "global" or name == "identity":
        return np.zeros(len(p), int)
    loc = p @ m.WIDTH
    sd = np.sqrt((p @ (m.WIDTH**2 + 1.0 / 3.0) - loc * loc).clip(0.0))
    a = np.searchsorted([17.0, 32.0, 55.0, 85.0], sd)
    b = np.searchsorted([100.0, 165.0, 245.0], loc)
    if name == "scale":
        return a
    if name == "location":
        return b
    if name == "joint":
        return 4 * a + b
    raise ValueError(name)


def apply(p, cal):
    p = m.normalize_mass(p)
    if cal is None or cal["name"] == "identity":
        return p
    g = groups(p, cal["name"])
    u = m.cdf(p)
    t = u.copy()
    for i in np.unique(g):
        ok = g == i
        t[ok] = np.interp(u[ok], cal["bins"], cal["curves"].get(str(i), cal["global_curve"]))
    # A quantile may fall inside a bin. Match the two slopes bracketing
    # p=0.5 so linear interpolation within that bin gives exactly the old median.
    r = np.arange(len(p))
    j = ((u < 0.5).sum(1) - 1).clip(0, m.N - 1)
    dl = 0.5 - u[r, j]
    dr = u[r, j + 1] - 0.5
    a = np.divide(0.5 - t[r, j], dl, out=np.full_like(dl, 10.0), where=dl > 1.0e-11)
    b = np.divide(t[r, j + 1] - 0.5, dr, out=np.full_like(dr, 10.0), where=dr > 1.0e-11)
    common = np.minimum(a, b).clip(0.0001, 10.0)
    t[r, j] = 0.5 - dl * common
    t[r, j + 1] = 0.5 + dr * common
    # No extrapolation at the edges, even in an extremely concentrated posterior.
    edge = (j == 0) | (j == m.N - 1)
    t[edge] = u[edge]
    t[:, 0] = 0.0
    t[:, -1] = 1.0
    v = np.diff(t, axis=1)
    if v.min() < -1.0e-9:
        raise ValueError("CDF is not increasing")
    return m.normalize_mass(v)
