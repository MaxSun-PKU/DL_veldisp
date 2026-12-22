"""Recalculate the unbinned mass–dispersion fits from the released measurements."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from .calibration import calibrate

ROOT = Path(__file__).resolve().parent


def paper_sample():
    """Return a fresh structured array of 463 eligible SDSS spectra with recalculated flags.

    Recompute log widths from the stored spectral diagnostics. No survey downloads
    or template preparation are needed. Every selected object is checked by ID.
    """
    checks = json.loads((ROOT / "checksums.json").read_text())
    for name in [
        "examples/selection.csv",
        "weights/local_errors.npz",
        "weights/calibration.json",
    ]:
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != checks[name]:
            raise ValueError(f"Reinstall this release to restore {name}")
    data = np.genfromtxt(
        ROOT / "examples/selection.csv", delimiter=",", names=True, dtype=None, encoding="utf-8"
    )
    if len(data) != 463 or len(np.unique(data["spec"])) != 463:
        raise ValueError("Expected one row for each of the 463 spectra")
    for row in data:
        features = dict(zip(data.dtype.names, row))
        model = calibrate({**features, "sigma_star": row["sigma"]})
        for key in ("risk_dex", "sx_cal", "fractional_error", "sigma_lower", "sigma_upper"):
            if not np.isclose(row[key], model[key], rtol=1.0e-6, atol=1.0e-9):
                raise ValueError(f"{row['spec']}: inconsistent {key}")
            row[key] = model[key]
        before = row["pp_use"] and not row["calibration_overlap"]
        absorbed = row["clean_n"] >= 2
        masks = {
            "expanded": absorbed,
            "selected": model["strict20"],
            "before_abs": before,
            "after_abs": before and absorbed,
            "common": before and model["strict20"],
        }
        for flag, keep in masks.items():
            if row[flag] != keep:
                raise ValueError(f"{row['spec']}: inconsistent {flag}")
            row[flag] = keep
    return data


def _fit(data, method):
    sigma, error = ("sigma", "sx_cal") if method == "network" else ("ppxf", "pp_sx")
    x = np.log10(data[sigma] / 100.0)
    y = data["GH05_logM"]
    sx, sy = data[error], data["GH05_dlogM"]

    # Profile out the intercept. Minimizing this sum is linear orthogonal
    # distance regression with independent, heteroscedastic errors on both axes.
    def profile(beta):
        w = 1.0 / (sy**2 + (beta * sx) ** 2)
        alpha = np.average(y - beta * x, weights=w)
        return alpha, np.sum(w * (y - alpha - beta * x) ** 2)

    fit = minimize_scalar(lambda b: profile(b)[1], method="brent", options={"xtol": 1.0e-12})
    if not fit.success:
        raise RuntimeError(fit.message)
    alpha, _ = profile(fit.x)
    return {
        "method": method,
        "n": len(data),
        "alpha100": float(alpha),
        "slope": float(fit.x),
        "pearson_r": float(np.corrcoef(x, y)[0, 1]),
    }


def paper_fits():
    """Fit Figure 10 using individual measurements. The intercept is at 100 km/s."""
    data = paper_sample()
    results = []
    for label, flag in [
        ("primary", "selected"),
        ("before", "before_abs"),
        ("absorption", "after_abs"),
        ("paired", "common"),
    ]:
        for method in ["network"] if label == "primary" else ["network", "pPXF"]:
            results.append(dict(sample=label, **_fit(data[data[flag]], method)))
    return results
