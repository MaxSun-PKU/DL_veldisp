from dataclasses import dataclass

import numpy as np

from . import v13_inputs as masks
from . import v13_stellar as stellar
from .v14_blue import C, H, K, prepare

FEATURES = ("flux", "ivar", "lsf", "valid", "sigma_mask")
_W = stellar.w
_BLUE = (_W >= 3910) & (_W <= 4060)
_K = np.abs(_W - K) <= 5
_H = np.abs(_W - H) <= 5
_FE = (_W >= 5250) & (_W <= 5820)
_CAT = (_W >= 8470) & (_W <= 8700)
_CAT_CORE = np.minimum.reduce([abs(_W - t) for t in (8500.36, 8544.44, 8664.52)]) <= 5
_REF = (_W > 5050) & (_W < 5150)
_NOT_H = (_W < 3955) | (_W > 3985)


def wave():
    return _W.copy()


def _support(use):
    """Same primary path as V14Net. H never grants support."""

    def core(band, centers):
        m = use & band
        return bool(np.any(m[:-2] & m[1:-1] & m[2:] & centers[1:-1]))

    return core(_BLUE, _K), core(_FE, _FE), core(_CAT, _CAT_CORE)


@dataclass
class _Projection:
    src: np.ndarray
    left: np.ndarray
    right: np.ndarray
    alpha: np.ndarray
    op: object
    valid: np.ndarray
    sigma_mask: np.ndarray
    instrument: np.ndarray

    def apply(self, native, variance=False):
        raw = np.where(self.src, np.asarray(native, dtype=np.float64), 0.0)
        a = self.alpha
        if variance:
            result = (1 - a) ** 2 * raw[self.left] + a**2 * raw[self.right]
            result[_BLUE] = self.op.variance(raw)
        else:
            result = (1 - a) * raw[self.left] + a * raw[self.right]
            result[_BLUE] = self.op.apply(raw)
        return np.where(self.valid, result, 0.0)


def _project(native, mask, inst, z):
    """One native-grid stencil for observed flux, synthetic noise and variances."""
    if not np.isfinite(z) or z <= 0:
        raise ValueError("Expected positive redshift")
    x = np.asarray(native, dtype=np.float64)
    s = np.asarray(inst, dtype=np.float64)
    if x.ndim != 1 or x.shape != s.shape or np.shape(mask) != x.shape:
        raise ValueError("Bad native grid")
    src = (
        np.asarray(mask, dtype=bool)
        & np.isfinite(s)
        & (s >= 20.0)
        & (s <= 160.0)
        & (x >= 3800.0)
        & (x <= 9200.0)
        & ~masks.ha_mask(x / (1.0 + float(z)))
    )
    op = prepare(x, src, s, z, _W, floor=82.0)
    target = _W.astype(np.float64) * (1.0 + float(z))
    j = np.searchsorted(x, target).clip(1, len(x) - 1)
    i = j - 1
    a = np.clip((target - x[i]) / (x[j] - x[i]), 0.0, 1.0)
    valid = (target >= x[0]) & (target <= x[-1]) & ((a == 1.0) | src[i]) & ((a == 0.0) | src[j])
    # The second moment includes the separation of the native pixel centers.
    # Fill absent LSF outside observable windows only for mock synthesis.
    ss = np.where(src, s, 0.0)
    inst2 = (1 - a) * (ss[i] ** 2 + (C * np.log(x[i] / target)) ** 2) + a * (
        ss[j] ** 2 + (C * np.log(x[j] / target)) ** 2
    )
    inst2[_BLUE] = op.lsf**2
    valid[_BLUE] = op.valid
    eff = np.sqrt(inst2)
    if valid.any():
        eff[~valid] = np.interp(_W[~valid], _W[valid], eff[valid])
    else:
        eff.fill(82.0)
    valid, _, use, _, _ = masks.masks(_W, valid & stellar.supported_mask(_W, eff))
    return _Projection(src, i, j, a, op, valid, use, eff)


def _pack(proj, flux, var):
    v = proj.valid
    if not (np.isfinite(flux[v]).all() and np.isfinite(var[v]).all() and (var[v] > 0).all()):
        raise ValueError("Nonfinite input or variance")
    inverse = np.divide(1.0, var, out=np.zeros_like(var, dtype=float), where=v)
    m = proj.sigma_mask
    return {
        "flux": np.where(v, flux, 0.0).astype("f4"),
        "ivar": inverse.astype("f4"),
        "lsf": np.where(v, proj.instrument, 0.0).astype("f4"),
        "valid": v,
        "sigma_mask": m,
        "supported": any(_support(m)),
    }


def observed(path, z):
    """Single SDSS spectrum. Return empty arrays with supported=False for empty masks."""
    # Read only spectral arrays. WDISP is in pixels. Estimate their velocity
    # span from endpoints exactly as the v13 noise library does. Do not use
    # the median first difference of rounded float32 LOGLAM values.
    from astropy.io import fits

    with fits.open(path, memmap=False) as hd:
        tab = hd["COADD"].data
        keys = {k.lower(): k for k in tab.names}
        if "wdisp" not in keys:
            raise ValueError("No SDSS WDISP vector")
        loglam, f, iv, wd = [
            np.asarray(tab[keys[k]], dtype=float) for k in ("loglam", "flux", "ivar", "wdisp")
        ]
        and_mask = np.asarray(tab[keys["and_mask"]])
    native = (10.0**loglam).astype("f4")
    inst = (wd * (C * np.log(10.0) * (loglam[-1] - loglam[0]) / (len(loglam) - 1))).astype("f4")
    good = (and_mask == 0) & np.isfinite(f) & np.isfinite(iv) & (iv > 0)
    proj = _project(native, good, inst, z)
    rawvar = np.divide(1.0, iv, out=np.zeros_like(iv), where=proj.src)
    return _pack(proj, proj.apply(f), proj.apply(rawvar, variance=True))


def _snr(data, sel):
    v = data["valid"] & sel
    return float(np.median(abs(data["flux"][v]) * np.sqrt(data["ivar"][v]))) if v.any() else 0.0
