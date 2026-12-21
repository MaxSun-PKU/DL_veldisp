"""Median-preserving interval calibration. Quantities in km/s."""

import numpy as np
from scipy.special import ndtr, ndtri

from .xpredict import GRID

KNOTS = np.array(
    [
        0.0,
        0.10,
        0.20,
        0.30,
        0.40,
        0.5,
        0.60,
        0.68,
        0.75,
        0.80,
        0.85,
        0.90,
        0.95,
        0.98,
        0.995,
        1.0,
    ]
)
I05, I16, I50, I84, I95 = np.searchsorted(GRID, [0.05, 0.16, 0.50, 0.84, 0.95])
CENTRAL = np.array([0.68, 0.90])
QQ = np.array([0.05, 0.16, 0.84, 0.95])


def widths(q):
    return 0.5 * (q[:, I84] - q[:, I16])


def strata(q, level):
    if level == 0:
        return np.zeros(len(q), int)
    s = np.searchsorted([14.0, 32.0], widths(q))
    if level == 1:
        return s
    if level == 2:
        return s * 2 + (q[:, I50] > 140.0)
    raise ValueError(level)


def shape(q, rule):
    if rule == "raw":
        return q
    mid = q[:, I50 : I50 + 1]
    if rule == "symmetric":
        r = mid + 0.5 * (q - q[:, ::-1])
    elif rule in ("normal", "floor"):
        sd = widths(q) / ndtri(0.84)
        if rule == "floor":
            sd = np.hypot(sd, 8.0)
        r = mid + sd[:, None] * ndtri(GRID.clip(1.0e-10, 1.0 - 1.0e-10))[None, :]
    else:
        raise ValueError(rule)
    return np.maximum(0.0, r)


def _integral(q, u, err):
    # Exact CDF of a piecewise linear quantile curve with independent
    # Gaussian measurement noise. Each segment is uniform or a point mass.
    z = (u[:, None] - q) / err[:, None]
    P = z * ndtr(z) + np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    dz = (q[:, 1:] - q[:, :-1]) / err[:, None]
    data = np.divide(P[:, :-1] - P[:, 1:], dz, where=dz > 1.0e-7, out=np.zeros_like(dz))
    i, j = np.where(dz <= 1.0e-7)
    data[i, j] = ndtr(0.5 * (z[i, j] + z[i, j + 1]))
    return (data @ np.diff(GRID)).clip(0.0, 1.0)


def cdf(q, y, e=0.0):
    y = np.broadcast_to(np.asarray(y, float), (len(q),))
    e = np.broadcast_to(np.asarray(e, float), (len(q),))
    if not (np.isfinite(y + e).all() and (e >= 0).all()):
        raise ValueError("Invalid observation or uncertainty")
    out = np.empty(len(q))
    pos = e > 1.0e-6
    if (~pos).any():
        out[~pos] = [np.interp(a, b, GRID) for a, b in zip(y[~pos], q[~pos])]
    for sel in np.array_split(np.flatnonzero(pos), max(1, int(np.ceil(pos.sum() / 1024.0)))):
        if len(sel):
            out[sel] = _integral(q[sel], y[sel], e[sel])
    return out


def quantiles(q, e=0.0, levels=QQ):
    e = np.broadcast_to(np.asarray(e, float), (len(q),))
    if not (np.isfinite(e).all() and (e >= 0).all()):
        raise ValueError("Negative or nonfinite reference error")
    levels = np.asarray(levels, float)
    if not (np.all((levels > 0.0) & (levels < 1.0)) and np.isfinite(q).all()):
        raise ValueError("Invalid forecast")
    out = np.array([np.interp(levels, GRID, r) for r in q])
    pos = np.flatnonzero(e > 1.0e-6)
    # The narrowest reference errors can be much smaller than the original
    # 2 km/s network grid. Integrate the segments rather than perturb endpoints.
    for ids in np.array_split(pos, max(1, int(np.ceil(len(pos) / 320.0)))):
        if not len(ids):
            continue
        a = q[ids]
        s = e[ids]
        for j, prob in enumerate(levels):
            lo = a[:, 0] - 8 * s
            hi = a[:, -1] + 8 * s
            # For probabilities strictly inside the grid, bisection with a
            # Gaussian-tail bracket is monotone even in multimodal cases.
            shift = min(1.0e-6, 0.1 * min(prob, 1.0 - prob))
            lo = np.maximum(
                lo, np.array([np.interp(prob - shift, GRID, r) for r in a]) - 5.5 * s
            )
            hi = np.minimum(
                hi, np.array([np.interp(prob + shift, GRID, r) for r in a]) + 5.5 * s
            )
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                v = _integral(a, mid, s)
                lo = np.where(v < prob, mid, lo)
                hi = np.where(v < prob, hi, mid)
            out[ids, j] = (lo + hi) * 0.5
    assert np.isfinite(out).all()
    return out


def apply(q, pars):
    if pars is None or pars.get("shape") == "identity":
        return q.copy()
    base = shape(q, pars["shape"])
    labels = strata(q, pars["level"])
    out = np.empty_like(base)
    for i in np.unique(labels):
        t = np.zeros_like(GRID)
        for side in ["left", "right"]:
            curves = pars["maps"][side]
            curve = curves.get(str(i), curves["all"])
            sel = GRID <= 0.5 if side == "left" else GRID > 0.5
            sign = -1.0 if side == "left" else 1.0
            p = np.interp(abs(2.0 * GRID[sel] - 1.0), KNOTS, curve)
            t[sel] = 0.5 * (1.0 + sign * p)
        v = labels == i
        k = np.searchsorted(GRID, t).clip(1, len(GRID) - 1)
        u = (t - GRID[k - 1]) / (GRID[k] - GRID[k - 1])
        a = base[v]
        out[v] = (1.0 - u) * a[:, k - 1] + u * a[:, k]
    if not np.all(np.diff(out, axis=1) >= -1.0e-8):
        raise ValueError("Crossing quantiles")
    np.testing.assert_allclose(out[:, I50], q[:, I50], rtol=1.0e-11, atol=1.0e-9)
    return np.maximum.accumulate(out, 1)
