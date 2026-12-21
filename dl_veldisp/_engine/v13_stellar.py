from pathlib import Path

import numpy as np

SIGMA_MIN = 30.0
with np.load(Path(__file__).with_name("grid.npz")) as a:
    w, sig, valid = a["wave"], a["sig"], a["valid"]


def supported_mask(wave, sigma_inst_grid=None):
    idx = np.searchsorted(w, wave)
    if not np.array_equal(w[idx], wave):
        raise ValueError("Grid mismatch")
    if sigma_inst_grid is None:
        return valid[idx].copy()
    inst = np.asarray(sigma_inst_grid, dtype=np.float64)
    return (
        valid[idx] & np.isfinite(inst) & (inst > 0) & (inst**2 + SIGMA_MIN**2 >= sig[idx] ** 2)
    )
