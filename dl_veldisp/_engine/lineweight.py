"""Learn a bounded inverse-variance multiplier from known nuclear contamination.
Always evaluate on the original grid. Neither rest-frame forbidden pixels nor
the external reference, black-hole mass, redshift or host fraction is an input.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d

from . import kinematics20 as k
from . import xmask, xspace

W = k.get_grid()["wave"]
ROOT = Path(__file__).resolve().parent
ASSET = ROOT / "line_weights.npz"
# Use one grid for all reliability controls. The baseline uses wider fixed
# exclusions. A second branch allows additional line wings. All wavelengths
# are rest-frame vacuum Angstrom.
OPEN = (
    (3660, 3910, 5),
    (3910, 4060, 4),
    (4060, 4237, 4),
    (4237, 4387, 4),
    (4387, 4655, 5),
    (4655, 4815, 4),
    (5042, 5250, 4),
    (5250, 5480, 3),
    (5480, 5800, 4),
    (7370, 7950, 6),
    (7950, 8410, 5),
    (8470, 8810, 4),
)
VETO = (
    (3718, 3739),
    (3861, 3876),
    (3885, 3896),
    (3960, 3983),
    (4094, 4113),
    (4330, 4353),
    (4360, 4373),
    (4674, 4702),
    (5573, 5585),
    (5715, 5731),
    (7641, 7655),
    (7747, 7758),
    (8229, 8247),
    (8430, 8474),
)


def define():
    xmask.CHOICES.update({"freeband": (OPEN, VETO), "wideband": (xspace.WIDER, xspace.EXCLUDE)})


define()


def supports(tag):
    return np.sort(np.concatenate([xmask.design(tag, i)[0] for i in range(12)]))


ALLOWED = np.zeros(len(W), bool)
ALLOWED[np.union1d(supports("freeband"), supports("wideband"))] = True
assert not ALLOWED[(W > 4825.0) & (W < 5042.0)].any()
assert not ALLOWED[(W > 5800.0) & (W < 7370.0)].any()


def box(a, length):
    return uniform_filter1d(a, length, axis=1, mode="constant", cval=0.0)


def usable(d):
    return (
        ALLOWED[None, :]
        & d["valid"]
        & (d["ivar"] > 0)
        & (d["lsf"] > 0)
        & np.isfinite(d["ivar"])
        & np.isfinite(d["lsf"])
        & np.isfinite(d["flux"])
    )


def inputs(d):
    """Sparse feature array returned on the permitted pixels only. Flux-scale invariant."""
    ok = usable(d)
    iv = np.where(ok, d["ivar"], 0.0).astype("f4")
    sf = np.sqrt(iv)
    f = np.where(ok, d["flux"], 0.0).astype("f4")

    # Local flux estimates with explicit gaps. Smooth inverse-noise weighting
    # limits the contribution of isolated very high inverse variance pixels.
    def mean(r):
        den = box(sf, r)
        return np.divide(box(sf * f, r), den, out=f.copy(), where=den > sf * 0.0001 + 1.0e-22)

    b, c, h, l = mean(3), mean(7), mean(15), mean(39)
    scale = sf / np.sqrt(1.0 + (0.010 * l * sf) ** 2)
    # Positive excursions, absorption shoulders and shape information are
    # defined relative to a local continuum. No global normalizing flux.
    idx = np.nonzero(ok)

    def pick(a):
        return a[idx].astype("f4")

    inputs = [
        np.arcsinh(pick(scale * (hi - lo)) * g)
        for hi, lo, g in [
            (f, b, 0.7),
            (f, c, 0.65),
            (b, h, 1.0),
            (c, h, 1.6),
            (h, l, 1.9),
            (c, l, 1.1),
            (b, l, 0.8),
        ]
    ]
    u = ((f - l) * sf).clip(-15.0, 15.0)
    for v in [u * u, np.maximum(0.0, u) ** 2]:
        inputs.append(np.log1p(pick(box(v, 15)).clip(0.0)))
    inputs.extend(
        [
            np.arcsinh(pick(l * sf) / 10.0),
            np.arcsinh(pick((l - h) * sf) / 2.0),
            pick(box(ok.astype("f4"), 15)),
            pick(d["lsf"]).clip(0.0, 250.0) / 80.0,
            np.log(pick(sf) / np.maximum(pick(box(sf, 15)), 1.0e-20)).clip(-3.0, 3.0),
        ]
    )
    x = np.column_stack(inputs).astype("f4")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite reliability inputs")
    return idx, x


def features(x, i, a):
    return np.concatenate([x, a["prior"][i, :]], 1)


def applynet(x, a):
    x = (x - a["mu"]) / a["sd"]
    x = x.clip(-6.0, 6.0)
    for i in range(3):
        v = x @ a[f"kernel{i}"] + a[f"offset{i}"]
        if i != 2:
            x = v / (1.0 + np.exp(-v.clip(-40.0, 40.0)))
    return 1.0 / (1.0 + np.exp(-v.clip(-20.0, 20.0)))


@lru_cache(2)
def load(path=ASSET):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def multiplier(d, version="learn", bs=64, asset=None):
    a = asset if asset is not None else load()
    target = np.ones(d["ivar"].shape, "f4")
    if version == "identity":
        return target
    for j in range(0, len(target), bs):
        part = slice(j, j + bs)
        dd = {k: d[k][part] for k in ("flux", "ivar", "valid", "lsf")}
        if version == "prior":
            r, s = np.nonzero(usable(dd))
            y = a["fixed"][s]
        else:
            (r, s), x = inputs(dd)
            p = applynet(features(x, s, a), a)
            if version == "learn":
                y = p[:, 0]
            elif version == "strong":
                y = p[:, 1]
            elif version == "mix":
                y = np.sqrt(np.maximum(0.0001, p[:, 0] * p[:, 1]))
            else:
                raise KeyError(version)
        target[part][r, s] = np.clip(y, 0.03, 1.0)
    assert np.isfinite(target).all() and target.min() >= 0.0299 and target.max() <= 1.0
    return target


def mapped(d, version, asset=None):
    return dict(d, ivar=d["ivar"] * multiplier(d, version, asset=asset))
