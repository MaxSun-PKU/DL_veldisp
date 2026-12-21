"""CPU-only implementation. No sky catalog, pPXF estimate or mass input."""

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr

from . import intervals22, xencode
from . import model22 as m

GRID = np.unique(
    np.r_[
        np.linspace(0.0, 1.0, 201),
        [
            1.0e-9,
            0.00001,
            0.0001,
            0.001,
            0.002,
            0.998,
            0.999,
            0.9999,
            0.99999,
            1.0 - 1.0e-9,
        ],
    ]
).round(10)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prior():
    # Intrinsic v21 density, used for a bounded diagnostic flattening.
    edge = np.array([30.0, 60.0, 80.0, 120.0, 180.0, 250.0, 400.0, 700.0])
    wt = np.array([0.07, 0.08, 0.18, 0.20, 0.19, 0.16, 0.12])
    alt = np.diff(np.interp(m.EDGES, edge, np.r_[0.0, wt.cumsum()]))
    p = np.diff(ndtr(np.log(m.EDGES / 150.0) / 0.44))
    return 0.72 * p / p.sum() + 0.28 * alt


@lru_cache(1)
def tweak():
    density = gaussian_filter1d(prior(), 10.0)
    ratio = np.clip(density.max() / density, 1.0, 3.2)
    taper = np.interp(m.WIDTH, [30.0, 65.0, 305.0, 440.0], [0.0, 1.0, 1.0, 0.0])
    return np.log(ratio) * taper


def flatten(p, alpha):
    if not alpha:
        return m.normalize_mass(p)
    a = m.normalize_mass(p)
    # Reduce the modification for essentially uninformative spectra.
    u = a @ m.WIDTH
    sd = np.sqrt((a @ (m.WIDTH**2 + 1.0 / 3.0) - u**2).clip(0.0))
    return m.normalize_mass(
        a * np.exp(alpha * tweak()[None, :] / (1.0 + (sd[:, None] / 79.0) ** 4))
    )


def toq(p, grid=GRID):
    return np.stack([np.interp(grid, u, m.EDGES) for u in m.cdf(p)])


def summarize(q, grid=GRID):
    inds = np.searchsorted(grid, [0.05, 0.16, 0.5, 0.84, 0.95])
    a, b = q[:, :-1], q[:, 1:]
    h = np.diff(grid)
    u = ((a + b) * 0.5) @ h
    v = ((a * a + b * b + a * b) / 3.0) @ h
    out = {"mu": u, "sd": np.sqrt((v - u * u).clip(0.0))}
    out.update(zip(["q05", "q16", "median", "q84", "q95"], q[:, inds].T))
    return out


def encode(d, groups):
    keys = {k["input"] for group in groups for k in group["members"]}
    attrs = {}
    for tag in sorted({k.split("_")[1] for k in keys}):
        if "L_" + tag in keys or "F_" + tag in keys:
            a = attrs["L_" + tag] = xencode.extract(d, "L_" + tag)
        if "F_" + tag in keys:
            b = xencode.extract(d, "S_" + tag)
            attrs["F_" + tag] = xencode.fuse(b, a)
    assert keys <= set(attrs)
    return attrs


def predict_group(attrs, group, nets):
    p = 0.0
    v = 0.0
    v2 = 0.0
    assert np.isclose(sum(t["weight"] for t in group["members"]), 1.0)
    for r in group["members"]:
        w = r["weight"]
        u, x, y = m.individual(attrs[r["input"]], nets[r["name"]])
        p = p + w * u
        v = v + w * x
        v2 = v2 + w * y
    raw = m.normalize_mass(p)
    p = intervals22.apply(raw, group.get("calibration"))
    return p, v, v2
