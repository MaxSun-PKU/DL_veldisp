"""Both measurement branches take only four pixel arrays."""

from . import xlocal, xshared
from .features22 import fuse
from .responses21 import FIELDS, concatenate


def inputs(d, key):
    basis, tag = key.split("_")
    assert basis in ("L", "F", "S")
    if basis == "S":
        return xshared.process(d, tag)
    out = xlocal.process(d, tag)
    return out if basis == "L" else fuse(xshared.process(d, tag), out)


def extract(d, key, bs=96):
    return concatenate(
        [
            inputs({k: d[k][i : i + bs] for k in FIELDS}, key)
            for i in range(0, len(d["flux"]), bs)
        ]
    )
