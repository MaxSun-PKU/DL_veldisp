"""Read the windows and per-pixel weights applied before template projection.
Pixel weights here are not neural attention scores or independent information.
The same valid-pixel condition and per-window cap are used by both encoders.
"""

import numpy as np

from . import kinematics20 as k
from . import xmask


def pixels(d, mask):
    x = xmask.protect(d, mask)
    name = mask
    ok = (
        d["valid"].astype(bool)
        & np.isfinite(d["flux"] + d["ivar"] + d["lsf"])
        & (d["ivar"] > 0)
        & (d["lsf"] > 0)
    )
    band = np.full(ok.shape[1], -1, int)
    used = np.zeros_like(ok)
    wt = np.zeros_like(d["ivar"], float)
    cap = wt.copy()
    win = np.zeros((len(ok), k.B), bool)
    for j in range(k.B):
        idx, p = xmask.design(name, j)
        assert np.all(band[idx] == -1)
        band[idx] = j
        g = ok[:, idx]
        n = g.sum(1)
        norm = n.clip(1)
        v = (g @ (p[:, 1] ** 2)) / norm - ((g @ p[:, 1]) / norm) ** 2
        on = (n >= max(15, 0.27 * len(idx))) & (v > 0.068)
        win[:, j] = on
        used[:, idx] = g & on[:, None]
        raw = np.where(used[:, idx], x["ivar"][:, idx], 0.0).astype(float)
        wt[:, idx] = raw
        cap[:, idx] = np.minimum(raw, 4.0 * raw.sum(1, keepdims=True) / norm[:, None])
    ratio = np.divide(wt, d["ivar"], where=used, out=np.zeros_like(wt))
    frac = np.divide(cap, d["ivar"], where=used, out=np.zeros_like(wt))
    assert np.all((ratio >= 0.0) & (ratio <= 1.00001)) and not (used & ~ok).any()
    return {"window": band, "used": used, "scale": ratio, "capped": frac, "windows": win}
