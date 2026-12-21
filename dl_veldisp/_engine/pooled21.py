from .._templates import table

"""Cross-window matched stellar responses with common and free amplitudes.

All mixture templates are fixed spectra. This is a bank of linear projections,
not a pPXF call and not a teacher model. The nonlinear readout is supervised
only by the injected kinematic labels. The tables are built from the original stellar library.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import kinematics20 as k

HERE = Path(__file__).resolve().parent
ASSET = table("pooled_filters.npz")
T = 8


@lru_cache(maxsize=1)
def bank():
    with np.load(ASSET) as f:
        np.testing.assert_allclose(f["wavelength"], k.get_grid()["wave"])
        return f["template"]
