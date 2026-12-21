"""Feed local absorption gradients to a bounded readout. No catalog features."""

import numpy as np

from .xpredict import GRID

CARRIER = "joint2"
MASKS = ["base", "wings"]


def apply(q, shift):
    # Taper the displacement to zero at both ends of the allowed support.
    # Reassess the resulting interval shape on separate calibration data.
    y = q[:, np.searchsorted(GRID, 0.50)]
    centre = np.clip(y + shift, 30.0 + 0.50, 700.0 - 0.50)
    dm = centre - y
    # For a displacement toward one boundary, limit compression there.
    left = np.clip((q - 30.0) / np.maximum(y[:, None] - 30.0, 0.0001), 0.0, 1.0)
    right = np.clip((700.0 - q) / np.maximum(700.0 - y[:, None], 0.0001), 0.0, 1.0)
    taper = np.where(
        dm[:, None] < 0.0, np.minimum(left, right * 1.8), np.minimum(right, left * 1.8)
    )
    z = q + dm[:, None] * taper
    assert np.min(np.diff(z, axis=1)) >= -1.0e-8
    np.testing.assert_allclose(z[:, np.searchsorted(GRID, 0.50)], centre, atol=1.0e-7)
    return z
