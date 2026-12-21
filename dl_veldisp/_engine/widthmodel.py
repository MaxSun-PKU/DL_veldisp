"""Median-preserving agreement curves. Reference errors enter observed intervals once."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtri

from . import xinterval as it

LEVELS = ["scalar", "shape", "window", "profile"]
BASE = "raw1_sides"
IDENTITY = "internal"


def scale_model(x, q, y, e, w, reg, split=False):
    half = it.widths(q).clip(2.0, None) / ndtri(0.84)
    center = q[:, it.I50]
    # Robust preliminary regression for dispersion around the locked median.
    # The final PIT and interval calculation uses the full convolution.
    mean = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w)).clip(0.03)
    mat = np.column_stack([np.ones(len(x)), ((x - mean) / scale).clip(-3.5, 3.5)])
    r = (y - center) ** 2
    params = {"mean": mean.tolist(), "scale": scale.tolist(), "b": []}
    masks = [y < center, y >= center] if split else [np.ones(len(w), bool)]
    for select in masks:
        wt = select * w
        wt /= wt.sum()
        penalty = np.full(mat.shape[1], reg)
        penalty[0] = 1.0e-4

        def objective(beta, wt=wt, penalty=penalty):
            log = mat @ beta
            ss = (half * np.exp(log.clip(-5.0, 5.0))) ** 2
            var = ss + e * e
            # Student-t working likelihood, 5 degrees of freedom.
            g = (1.0 - 6.0 * r / (5.0 * var + r)) * ss / var * (abs(log) < 5.0)
            cost = 0.5 * np.log(var) + 3.0 * np.log1p(r / (5.0 * var))
            return wt @ cost + 0.5 * (penalty @ beta**2), (wt * g) @ mat + penalty * beta

        res = minimize(
            objective,
            np.zeros(mat.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1.0e-10, "maxiter": 240},
        )
        if not res.success:
            raise ValueError(res.message)
        params["b"].append(res.x.tolist())
    return params


def scale(x, q, params, form):
    x = ((x - np.asarray(params["mean"])) / np.asarray(params["scale"])).clip(-3.5, 3.5)
    beta = np.asarray(params["b"])
    factors = np.exp(np.clip(beta[:, 0] + x @ beta[:, 1:].T, -np.log(3.0), np.log(3.0)))
    mid = q[:, it.I50 : it.I50 + 1]
    if form in ["normal", "split"]:
        sigma = it.widths(q).clip(2.0) / ndtri(0.84)
        delta = sigma[:, None] * ndtri(it.GRID.clip(1.0e-10, 1.0 - 1.0e-10))
        if form == "split":
            factors = np.where(it.GRID <= 0.5, factors[:, :1], factors[:, 1:])
    else:
        delta = q - mid
    return np.maximum(0.0, mid + delta * factors)


def get(f, design, q):
    return f[design["kind"]] if design["scope"] else np.empty((len(q), 0))


def apply(q, f, params):
    orig = q[:, it.I50]
    design = params["design"]
    if "scale" in params:
        q = scale(get(f, design, q), q, params["scale"], design["form"])
    if "rank" in params:
        q = it.apply(q, params["rank"])
    np.testing.assert_allclose(q[:, it.I50], orig, atol=1.0e-9, rtol=1.0e-12)
    if not np.isfinite(q).all() or np.min(np.diff(q, axis=1)) < -1.0e-8:
        raise ValueError("Invalid interval curve")
    return q
