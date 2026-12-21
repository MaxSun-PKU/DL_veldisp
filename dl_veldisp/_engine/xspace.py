"""Additional optical window options. All wavelengths are vacuum Angstrom.
Use local modes of the training-only AGN residuals after continuum removal.
Treat them as columns of the nuisance design on both data and template.
No flux interpolation across missing pixels or catalog information required."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from . import kinematics20 as k
from . import windows22 as old

WIDER = (
    (3660, 3910, 5),
    (3910, 4060, 4),
    (4060, 4237, 4),
    (4237, 4387, 4),
    (4387, 4655, 5),
    (4690, 4825, 3),
    (5042, 5250, 4),
    (5250, 5480, 3),
    (5480, 5800, 4),
    (7370, 7950, 6),
    (7950, 8410, 5),
    (8470, 8810, 4),
)
EXCLUDE = old.COMMON + (
    (4064, 4080),
    (4088, 4119),
    (4327, 4356),
    (4356, 4376),
    (4413, 4422),
    (4470, 4475),
    (5196, 5206),
    (5273, 5286),
)
TAGS = ("modes", "wider", "wings")
ASSET = Path(__file__).with_name("nuclear_modes.npz")


def intervals(tag):
    if tag == "modes":
        return old.RED, old.COMMON
    if tag in ("wider", "wings"):
        return WIDER, EXCLUDE
    raise ValueError(tag)


def base(tag, j):
    bounds, skip = intervals(tag)
    lo, hi, n = bounds[j]
    w = k.get_grid()["wave"]
    use = (w >= lo) & (w < hi)
    for a, b in skip:
        use &= (w < a) | (w > b)
    idx = np.flatnonzero(use)
    assert idx.min() >= k.POS and idx.max() < len(w) - k.POS and len(idx) > n + 20
    z = 2.0 * (w[idx] - lo) / (hi - lo) - 1.0
    return idx, np.polynomial.legendre.legvander(z, n).astype("f8")


@lru_cache(1)
def modes():
    with np.load(ASSET, allow_pickle=False) as f:
        return dict(f)


@lru_cache(64)
def design(tag, j):
    idx, p = base(tag, j)
    if tag == "wider":
        return idx, p
    h = tag + str(j)
    b = modes()
    assert np.array_equal(idx, b[h + "_idx"])
    return idx, np.column_stack((p, b[h + "_vectors"]))


def protect(d, tag):
    if tag not in TAGS:
        raise ValueError(tag)
    # The mode projection itself handles smooth emission structure.
    # Preserve the original positive-excursion weights on shared pixels.
    return old.protect(d, "red")
