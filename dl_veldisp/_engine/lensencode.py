"""Matched-window controls. Fused features and the same active pixel rule throughout."""

import numpy as np

from . import lineweight as lw
from . import xencode

METHODS = {
    "F_nativewide": ("wideband", "identity"),
    "F_smoothprior": ("wideband", "prior"),
    "F_smooth": ("wideband", "learn"),
    "F_detailed": ("wideband", "strong"),
    "F_extra": ("freeband", "identity"),
    "F_spectra": ("freeband", "learn"),
    "F_precise": ("freeband", "strong"),
}


def reweight(d, key):
    tag, version = METHODS[key]
    return lw.mapped(d, version), tag


def extract(d, key):
    block, tag = reweight(d, key)
    return xencode.extract(block, "F_" + tag)


def pair(d, key):
    t = extract(d, key)
    assert all(np.isfinite(a).all() for a in t.values())
    return t
