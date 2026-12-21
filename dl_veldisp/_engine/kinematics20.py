from .._templates import table

"""Line profile measurements only. Flux, inverse variance, LSF, masks.
All wavelength ranges in vacuum Angstrom; no emission-line or mass labels.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C = 299792.458
NAMES = (
    "H9",
    "CN",
    "CaK",
    "blue",
    "CN2",
    "G",
    "blueFe",
    "redFe",
    "Mg",
    "Fe1",
    "Fe2",
    "CaT",
)
# Vacuum Angstrom. Keep broad Balmer cores, narrow strong lines and the
# gap used in the observation operator out of the data and filter fits.
BANDS = (
    (3660, 3850, 4),
    (3850, 3910, 2),
    (3910, 3955, 2),
    (3990, 4060, 2),
    (4125, 4240, 3),
    (4240, 4325, 2),
    (4390, 4620, 4),
    (4705, 4800, 2),
    (5070, 5250, 3),
    (5250, 5480, 3),
    (5480, 5800, 4),
    (8470, 8700, 3),
)
SKIP = (
    (3718, 3739),
    (3860, 3879),
    (3883, 3898),
    (4140, 4148),
    (4413, 4421),
    (4710, 4721),
    (5196, 5206),
    (5710, 5735),
    (5572, 5585),
)
# Width of additional convolution, to be corrected for instrumental/template LSF.
BROAD = np.array(
    [
        0.0,
        22.0,
        37.0,
        52.0,
        68.0,
        85.0,
        105.0,
        128.0,
        155.0,
        187.0,
        223.0,
        267.0,
        320.0,
        382.0,
        455.0,
        542.0,
        638.0,
        730.0,
    ]
)
SIGMA = np.array(
    [
        30.0,
        45.0,
        60.0,
        80.0,
        100.0,
        125.0,
        150.0,
        180.0,
        215.0,
        260.0,
        310.0,
        370.0,
        445.0,
        530.0,
        620.0,
        700.0,
    ]
)
OFF = np.arange(-5, 6)
TYPES = 2
K = len(SIGMA)
D = len(OFF)
B = len(BANDS)
POS = 5


@lru_cache(maxsize=2)
def get_grid():
    with np.load(table("filters.npz"), allow_pickle=False) as f:
        return dict(f)
