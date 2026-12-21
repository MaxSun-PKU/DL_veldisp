"""Deployment of the selected convex combinations of quantile functions."""

import numpy as np

from . import gate22
from .xpredict import digest


def groups(point):
    return list(point["groups"]) + ([point["gate"]["group"]] if "gate" in point else [])


def entries(point):
    out = {}
    for g in groups(point):
        for r in g["members"]:
            name = r["name"]
            if name in out:
                assert out[name]["sha256"] == r["sha256"] and out[name]["input"] == r["input"]
            out[name] = r
    return out


def load_models(point, locate):
    models = {}
    for key, r in entries(point).items():
        p = locate(key)
        if digest(p) != r["sha256"]:
            raise ValueError("Checkpoint mismatch " + key)
        models[key] = gate22.load(p)
    for group in point["groups"]:
        rule = group.get("step")
        if rule and rule["rule"] == "learned":
            path = locate(group["name"]).with_suffix(".npz")
            if digest(path) != rule["sha256"]:
                raise ValueError("Readout mismatch")
            with np.load(path, allow_pickle=False) as f:
                models[group["name"]] = dict(f)
    return models
