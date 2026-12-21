import numpy as np

from . import data15 as sim
from .data15 import wave
from .v14_blue import BlueOperator, C, prepare

W = wave()
G_LO, G_HI, FLOOR = 4240.0, 4370.0, 82.0
G = (W >= G_LO) & (W <= G_HI)
CORE = (W >= 4280.0) & (W <= 4320.0)
FIELDS = ("flux", "ivar", "lsf", "valid")
N = int(G.sum())
GS = slice(int(np.flatnonzero(G)[0]), int(np.flatnonzero(G)[-1]) + 1)


def prepare_g(x, good, inst, z):
    """Return the same native smoothing + interpolation map as for Ca, at G.

    The inherited operator selects its rest-grid domain with fixed Ca bounds.
    A change of coordinate places this compact grid in that domain, keeping
    every native wavelength and the target observed wavelengths unchanged.
    """
    if not np.isfinite(z) or z <= 0:
        raise ValueError("Expected positive finite redshift")
    grid = W[G].astype(float)
    scale = 0.925
    op = prepare(x, good, inst, (1.0 + float(z)) / scale - 1.0, grid * scale, floor=FLOOR)
    if len(op.wave) != N:
        raise ValueError("G grid mismatch")
    valid = op.valid & sim.stellar.supported_mask(grid, op.lsf)
    return BlueOperator(grid, valid, op.lsf, op.A)


def _pack(op, flux, var):
    good = op.valid
    if not (
        np.isfinite(flux[good]).all()
        and np.isfinite(var[good]).all()
        and (var[good] > 0).all()
        and np.isfinite(op.lsf[good]).all()
    ):
        raise ValueError("Invalid recovered G data")
    ivar = np.divide(1.0, var, out=np.zeros_like(var), where=good)
    return {
        "flux": np.where(good, flux, 0.0).astype("f4"),
        "ivar": ivar.astype("f4"),
        "lsf": np.where(good, op.lsf, 0.0).astype("f4"),
        "valid": good,
    }


def _sdss_band(path, z):
    """Read only COADD data with the original SDSS quality rules."""
    from astropy.io import fits

    with fits.open(path, memmap=False) as hd:
        tab = hd["COADD"].data
        ll, flux, iv, wd = (
            np.asarray(tab[k], float) for k in ("loglam", "flux", "ivar", "wdisp")
        )
        mask = np.asarray(tab["and_mask"])
    native = (10.0**ll).astype("f4")
    inst = (wd * (C * np.log(10.0) * (ll[-1] - ll[0]) / (len(ll) - 1))).astype("f4")
    good = (mask == 0) & np.isfinite(flux) & np.isfinite(iv) & (iv > 0)
    op = prepare_g(native, good, inst, z)
    var = np.divide(1.0, iv, out=np.zeros_like(iv), where=good)
    return _pack(op, op.apply(np.where(good, flux, 0.0)), op.variance(var))


def observed(path, z):
    """Single COADD with G matched in the same way as the simulation."""
    row = sim.observed(path, z)
    x = _sdss_band(path, z)
    for k in FIELDS:
        row[k][GS] = x[k]
    return row
