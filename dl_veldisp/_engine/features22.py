"""Feature families on a single set of accepted pixels."""

import numpy as np


def fuse(b, a):
    # Common stellar amplitudes provide one likelihood surface. Per-band
    # residuals and independent templates provide a second view of discordance.
    q = b["meta"]
    r = a["meta"]
    np.testing.assert_array_equal(b["nwin"], a["nwin"])
    joint = np.column_stack(
        [
            q[:, 0],
            q[:, 2],
            r[:, 0],
            q[:, 3],
            q[:, 4],
            q[:, 6],
            r[:, 4],
            q[:, 7],
            q[:, 9],
            r[:, 7],
            q[:, 10],
            q[:, 11],
            q[:, 13],
            r[:, 11],
            q[:, 14:36],
            r[:, 20:36],
        ]
    )
    # The last 16 coordinates summarize the robust local profile.
    assert joint.shape == r.shape
    return {
        "x": a["x"],
        "meta": joint,
        "surface": np.stack([b["surface"][:, 0], a["surface"][:, 0]], 1),
        "nwin": a["nwin"],
    }
