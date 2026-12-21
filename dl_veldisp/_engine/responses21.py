"""Template diagnostics plus a joint response to velocity and line width.

Only spectrum, inverse variance, LSF and usable pixels enter this function.
Fixed stellar filters contain no trained variables and use the v20 sampling.
"""

import numpy as np

from . import kinematics20 as k

FIELDS = ("flux", "ivar", "lsf", "valid")
B, K, V = k.B, k.K, k.D
WIDTH = k.SIGMA
SPEED = k.OFF * 69.07398393715147


def parabola(x, y):
    """Local maximum on an irregular grid, clipped to the adjacent cells."""
    row = np.arange(len(y))
    i = y.argmax(-1)
    inside = (i > 0) & (i < len(x) - 1)
    mid = i.clip(1, len(x) - 2)
    a, b, c = [x[mid + j] for j in (-1, 0, 1)]
    l, m, r = [y[row, mid + j].astype(float) for j in (-1, 0, 1)]
    s = (m - l) / (b - a)
    t = ((r - m) / (c - b) - s) / (c - a)
    peak = np.clip((a + b) * 0.5 - s / (2.0 * np.minimum(t, -1e-12)), a, c)
    center = np.where(inside, peak, x[i])
    err = np.where(inside, 1.0 / np.sqrt(np.maximum(-2 * t, 1.0e-8)), 500.0)
    return center, np.minimum(err, 500.0)


def at_velocity(S, v):
    row = np.arange(len(v))
    center = v / SPEED[k.POS + 1] + k.POS
    j = np.rint(center).astype("i4").clip(1, V - 2)
    offset = np.clip(center - j, -1.0, 1.0)
    h = offset.reshape((-1,) + (1,) * (S.ndim - 2))
    a, b, c = [S[row, ..., j + t] for t in (-1, 0, 1)]
    return (b + 0.5 * h * ((c - a) + h * (c + a - 2.0 * b))).astype("f4")


def curve(x):
    best = x.max(-1, keepdims=True)
    return np.arcsinh(best[..., 0]), np.arcsinh((x - best) * np.clip(best, 1.0, 50.0)).reshape(
        len(x), B, -1
    )


def concatenate(items):
    first = items[0]
    return {key: np.concatenate([x[key] for x in items]) for key in first}
