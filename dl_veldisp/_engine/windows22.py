"""Vacuum rest wavelengths in Angstrom, applied after SDSS projection.
No labels, catalogue line strengths, black hole information or pPXF outputs.
"""

from functools import lru_cache

import numpy as np

from . import kinematics20 as k

MASKS = ("base", "fixed", "guard", "red")
RED = (
    (3660, 3910, 5),
    (3910, 4060, 4),
    (4125, 4240, 3),
    (4240, 4325, 2),
    (4385, 4620, 4),
    (4695, 4800, 3),
    (5070, 5250, 3),
    (5250, 5480, 3),
    (5480, 5800, 4),
    (7370, 7950, 6),
    (7950, 8410, 5),
    (8470, 8810, 4),
)
# Avoid strong/inevitably blended lines. The uncertain narrow cores in
# sensitive stellar regions get either a hard veto or a data-dependent weight.
COMMON = (
    (3716, 3742),
    (3860, 3879),
    (3883, 3898),
    (3959, 3985),
    (4137, 4149),
    (4707, 4724),
    (5571, 5586),
    (5710, 5736),
    (7640, 7656),
    (7745, 7759),
    (8228, 8250),
    (8430, 8474),
)
# Potential weak forbidden, helium, Balmer and Paschen emission.
# Intervals generously cover typical line offsets and SDSS pixels.
SUSPECT = (
    (3670, 3716),
    (3750, 3758),
    (3769, 3777),
    (3795, 3804),
    (3816, 3826),
    (3832, 3842),
    (3952, 3959),
    (4019, 4037),
    (4056, 4069),
    (4125, 4137),
    (4172, 4183),
    (4223, 4237),
    (4238, 4249),
    (4272, 4283),
    (4284, 4295),
    (4314, 4326),
    (4384, 4397),
    (4412, 4423),
    (4455, 4468),
    (4468, 4479),
    (4505, 4519),
    (4536, 4554),
    (4566, 4578),
    (4593, 4610),
    (4690, 4707),
    (4724, 4734),
    (4748, 4764),
    (4781, 4798),
    (5070, 5091),
    (5149, 5167),
    (5170, 5186),
    (5191, 5209),
    (5229, 5242),
    (5268, 5288),
    (5301, 5314),
    (5324, 5344),
    (5360, 5380),
    (5406, 5422),
    (5425, 5440),
    (5512, 5528),
    (5531, 5547),
    (5624, 5642),
    (5666, 5685),
    (5750, 5767),
    (5784, 5801),
    (7370, 7398),
    (7447, 7468),
    (7885, 7905),
    (8038, 8063),
    (8120, 8140),
    (8172, 8227),
    (8251, 8409),
    (8474, 8489),
    (8496, 8509),
    (8538, 8555),
    (8592, 8609),
    (8612, 8628),
    (8661, 8678),
    (8743, 8768),
)
HARD = (
    (3750, 3758),
    (3769, 3777),
    (3795, 3804),
    (3832, 3842),
    (4021, 4034),
    (4413, 4422),
    (4467, 4478),
    (5153, 5166),
    (5171, 5184),
    (5194, 5208),
    (5273, 5286),
    (5301, 5313),
    (5406, 5422),
    (5513, 5527),
    (5532, 5546),
    (5750, 5764),
    (8592, 8609),
    (8613, 8627),
)


def rules(mask):
    if mask not in MASKS:
        raise ValueError(mask)
    windows = RED if mask == "red" else k.BANDS
    skips = k.SKIP if mask == "base" else COMMON + (HARD if mask == "fixed" else ())
    return windows, skips


@lru_cache(maxsize=96)
def design(mask, j):
    bands, skip = rules(mask)
    left, right, n = bands[j]
    w = k.get_grid()["wave"]
    use = (w >= left) & (w < right)
    for a, b in skip:
        use &= (w < a) | (w > b)
    idx = np.flatnonzero(use)
    assert idx.min() >= k.POS and idx.max() < len(w) - k.POS and len(idx) > n + 14
    x = 2 * (w[idx] - left) / (right - left) - 1
    poly = np.polynomial.legendre.legvander(x, n).astype("f8")
    return idx, poly


@lru_cache(maxsize=12)
def hot_index(mask):
    w = k.get_grid()["wave"]
    ind = np.concatenate([design(mask, j)[0] for j in range(k.B)])
    flag = np.zeros_like(w, dtype=bool)
    for a, b in SUSPECT:
        flag |= (w >= a) & (w <= b)
    return ind[flag[ind]]


def protect(d, mask):
    """Compare positive structure against both shoulders at potential lines.
    Never fill an input mask. Rescale inverse variance by a bounded factor.
    Use a floor in continuum units to avoid excessive clipping at high S/N.
    """
    if mask not in ("guard", "red"):
        return d
    ind = hot_index(mask)
    f = d["flux"]
    w = d["ivar"]
    good = d["valid"].astype(bool) & np.isfinite(w) & np.isfinite(f) & (w > 0)

    # Averages computed by summing short stencils. Need both shoulders to
    # avoid turning steep continuum gradients at coverage edges into lines.
    def moments(steps):
        sf = 0.0
        sw = 0.0
        for step in steps:
            x = ind + step
            y = f[:, x]
            b = np.where(good[:, x], w[:, x], 0.0)
            sf = sf + np.where(b > 0, y, 0.0) * b
            sw = sw + b
        u = 1.0 / np.maximum(sw, 1.0e-24)
        return sf * u, u, sw > 0

    left, a, gl = moments((-10, -9, -8, -7, -6))
    right, b, gr = moments((6, 7, 8, 9, 10))
    mid, c, gm = moments((-1, 0, 1))
    cont = 0.5 * (left + right)
    den = np.sqrt(c + 0.25 * (a + b) + (0.018 * cont) ** 2 + (0.085 * (right - left)) ** 2)
    sn = np.where(gl & gr & gm & good[:, ind], (mid - cont) / np.maximum(den, 1e-15), 0.0)
    taper = (1.0 / (1.0 + (np.maximum(sn - 2.0, 0.0) / 1.8) ** 2)).clip(0.006, 1.0)
    weight = w.copy()
    weight[:, ind] *= taper
    return dict(d, ivar=weight)


def valid_counts(d, mask):
    result = []
    for j in range(k.B):
        idx, P = design(mask, j)
        ok = d["valid"][:, idx].astype(bool) & (d["ivar"][:, idx] > 0) & (d["lsf"][:, idx] > 0)
        count = ok.sum(1)
        nr = np.maximum(count, 1)
        var = (ok @ P[:, 1] ** 2) / nr - ((ok @ P[:, 1]) / nr) ** 2
        result.append((count >= max(15, 0.27 * len(idx))) & (var > 0.068))
    return np.stack(result, 1)
