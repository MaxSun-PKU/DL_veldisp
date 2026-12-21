"""Extension rest-frame windows (vacuum A). Preserve native pixel masks.
Static variants differ in their wavelength cuts, not in the template bank."""

from functools import lru_cache

import numpy as np

from . import kinematics20 as k
from . import windows22 as old

# Retain the isolated K feature and independent neighboring continuum,
# consolidate the adjacent CN and G region, and keep access to the far red.
SPLIT = (
    (3660, 3910, 5),
    (3910, 3957, 2),
    (3988, 4065, 2),
    (4125, 4325, 4),
    (4386, 4620, 4),
    (4700, 4800, 3),
    (5070, 5250, 3),
    (5250, 5480, 3),
    (5480, 5800, 4),
    (7370, 7950, 6),
    (7950, 8410, 5),
    (8470, 8780, 4),
)
NARROW = (
    (3718, 3740),
    (3860, 3879),
    (3883, 3898),
    (4139, 4148),
    (4413, 4421),
    (4710, 4722),
    (5196, 5206),
    (5572, 5585),
    (5710, 5735),
    (7642, 7653),
    (7747, 7757),
    (8230, 8248),
    (8430, 8474),
)
# A second test keeps independent optical windows, and restores metal-line
# regions that would otherwise be tapered at every positive excursion.
OPTICAL = tuple(k.BANDS[:-1]) + ((8470, 8780, 4),)
CHOICES = {
    "split": (SPLIT, NARROW),
    "compact": (OPTICAL, NARROW),
    "static": (old.RED, old.COMMON),
    "base": (k.BANDS, k.SKIP),
    "red": (old.RED, old.COMMON),
}


def rules(tag):
    if tag in CHOICES:
        return CHOICES[tag]
    from .xspace import intervals

    return intervals(tag)


@lru_cache(maxsize=144)
def design(tag, j):
    if tag not in CHOICES:
        from .xspace import design as other

        return other(tag, j)
    windows, skip = rules(tag)
    left, right, n = windows[j]
    w = k.get_grid()["wave"]
    use = (w >= left) & (w < right)
    for a, b in skip:
        use &= (w < a) | (w > b)
    ind = np.flatnonzero(use)
    assert ind.min() >= k.POS and ind.max() < len(w) - k.POS and len(ind) > n + 14
    u = 2 * (w[ind] - left) / (right - left) - 1
    return ind, np.polynomial.legendre.legvander(u, n).astype("f8")


def protect(d, tag):
    if tag not in CHOICES:
        from .xspace import protect as other

        return other(d, tag)
    return old.protect(d, tag) if tag == "red" else d
