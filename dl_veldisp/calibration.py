"""Source-dependent log-dispersion errors for the fixed v22.2 estimator."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

WEIGHTS = Path(__file__).resolve().parent / "weights"
LN10 = np.log(10.0)


def internal_error(q, probability):
    """Integrate the first two log moments of the piecewise linear quantile curve."""
    a, b = q[:-1], q[1:]
    x, y = np.log(a), np.log(b)
    h = b - a
    first = np.divide(b * (y - 1) - a * (x - 1), h, out=(x + y) / 2, where=h > 1.0e-5)
    second = np.divide(
        b * ((y - 1) ** 2 + 1) - a * ((x - 1) ** 2 + 1),
        h,
        out=((x + y) / 2) ** 2,
        where=h > 1.0e-5,
    )
    dp = np.diff(probability)
    return float(np.sqrt(max(0.0, second @ dp - (first @ dp) ** 2)) / LN10)


def _coordinates(t, sigma):
    width = np.maximum((t["q84"] - t["q16"]) / 2, 2.0)
    return np.stack(
        [
            np.log(sigma),
            np.log(width / sigma),
            np.log1p(t["sd"] / width),
            np.log1p(t["velocity_sd"] / 12.0),
            np.arcsinh(t["raw_spread"] / width),
            np.arcsinh((t["mu"] - sigma) / width),
            np.log(t["grid_lsf"]),
            np.log1p(t["grid_abs"]),
        ],
        axis=-1,
    )


@lru_cache(maxsize=1)
def _reference():
    cfg = json.loads((WEIGHTS / "calibration.json").read_text())
    with np.load(WEIGHTS / "local_errors.npz", allow_pickle=False) as bank:
        coords = _coordinates(bank, bank["sigma"])
        scales = np.maximum(coords.std(axis=0), 0.03)
        scales[2:] *= 2.0
        return cfg, coords / scales, scales, bank["weight"], bank["need"]


def _local_error(t, sigma):
    """Match distinct galaxies, then weight all eight views of each galaxy."""
    cfg, training, scales, weight, error = _reference()
    views = cfg["views"]
    query = _coordinates(t, sigma) / scales
    d2 = cdist(query[None, :], training, "sqeuclidean")[0]
    closest = d2.reshape(-1, views).min(axis=1)
    ids = np.argsort(closest)[: cfg["neighbors"]]
    radius2 = max(closest[ids[-1]], 1e-7)
    ix = (ids[:, None] * views + np.arange(views)).ravel()
    wt = weight[ix] * np.exp(-1.5 * d2[ix] / radius2)
    j = np.argsort(error[ix])
    rank = np.searchsorted(np.cumsum(wt[j]), cfg["quantile"] * wt[j].sum())
    return max(1.0e-4, float(error[ix[j[rank]]]))


def quality(clean_n, platequality, sx_cal):
    """Apply the spectral cuts within the eligible parent sample. sx_cal is in dex."""
    reasons = []
    if clean_n < 2:
        reasons.append("absorption")
    if platequality == "bad":
        reasons.append("bad_plate")
    elif platequality not in ("good", "marginal"):
        reasons.append("unknown_plate")
    if not np.isfinite(sx_cal) or sx_cal <= 0 or sx_cal * LN10 > 0.20:
        reasons.append("uncertainty")
    return not reasons, ",".join(reasons) or "pass"


def calibrate(features):
    """Return the paper error and cuts from observables, independent of mass and pPXF."""
    sigma = float(features["sigma_star"])
    risk = _local_error(features, sigma)
    cfg = _reference()[0]
    inst = features["inst_sigma_kms"]
    design = np.array(
        [
            1.0,
            np.log(max(0.005, features["raw_dex"]) / 0.06),
            np.log(risk / 0.06),
            np.log1p((inst / sigma) ** 2) - np.log(1.25),
            np.log(6.0 / (1.0 + min(features["abs_strength"], 20.0))),
            np.log(20.0 / np.clip(features["snr"], 5.0, 60.0)),
        ]
    )
    sx = float(np.exp(design @ cfg["coefficients"]) * cfg["k"])
    frac = float(sx * LN10)
    passed, reason = quality(features["clean_n"], features["platequality"], sx)
    return {
        "risk_dex": risk,
        "sx_cal": sx,
        "fractional_error": frac,
        "error_kms_linearized": sigma * frac,
        "sigma_lower": sigma * 10 ** (-sx),
        "sigma_upper": sigma * 10**sx,
        "below_inst": bool(sigma < inst),
        "strict20": passed,
        "quality_reason": reason,
    }


def attach(row, path, projected, q, probability):
    """Attach calibration diagnostics only to supported, in-domain predictions."""
    from ._engine.absorption import diagnostic, native_features

    row.update(native_features(path, row["redshift"]))
    row["raw_dex"] = internal_error(q, probability)
    if row["inst_sigma_kms"] is None:
        row["quality_reason"] = "no_instrumental_width"
        return
    row.update(diagnostic(projected))
    row.update(calibrate(row))
