"""Stellar aperture dispersion on one or more SDSS COADD spectra, v22.2.
The reported median is identical under both interval conventions.
Use --reference-error only for comparison to a separate external measurement.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..calibration import attach
from . import data17, relpredict, widthmodel, xmix
from . import xinterval as it
from . import xpredict as xp
from .responses21 import FIELDS

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "weights"


def path_check(path):
    from astropy.io import fits

    with fits.open(path, memmap=False) as h:
        if "COADD" not in h:
            raise ValueError("Missing SDSS COADD extension")
        d = h["COADD"].data
        needed = {"loglam", "flux", "wdisp", "and_mask", "ivar"}
        missing = needed - {k.lower() for k in d.names}
        if missing:
            raise ValueError("Missing SDSS columns " + str(missing))
        x = np.asarray(d["loglam"], float)
        if (
            x.ndim != 1
            or len(x) < 16
            or not np.all(np.isfinite(x))
            or not np.all(np.diff(x) > 0)
        ):
            raise ValueError("Invalid wavelength grid")
        dx = (x[-1] - x[0]) / (len(x) - 1)
        if np.max(abs(np.diff(x) - dx)) > 0.02 * dx:
            raise ValueError("Nonuniform log wavelength")


def tilt(q):
    # Same two alternatives as the fixed-posterior test of the original v22.
    BETA = np.log(2.0) / np.log(260.0 / 80.0)
    a = q[:, :-1]
    b = q[:, 1:]
    med = []
    for s in [-BETA, BETA]:
        # Exact density integral of a power of x on each uniform segment.
        dx = b - a
        h = np.divide(
            (b / 150.0) ** (1.0 + s) - (a / 150.0) ** (1.0 + s),
            (1.0 + s) * dx / 150.0,
            out=((a + b) / 300.0) ** s,
            where=abs(dx) > 1.0e-6,
        )
        r = np.cumsum(h * np.diff(xp.GRID), axis=1)
        r /= r[:, -1:]
        ix = (r < 0.5).sum(1)
        v = np.arange(len(q))
        lo = np.where(ix > 0, r[v, np.maximum(0, ix - 1)], 0.0)
        f = (0.5 - lo) / (r[v, ix] - lo)
        root = (1.0 - f) * a[v, ix] ** (1.0 + s) + f * b[v, ix] ** (1.0 + s)
        med.append(root ** (1.0 / (1.0 + s)))
    return {"prior_lo": med[0], "prior_hi": med[1], "prior_span": med[1] - med[0]}


def estimate(d, reference_error=None):
    """Input must be projected on the supplied grid. Returns rows, internal and transfer quantiles."""
    base, nets, point, lock, aux = loader()
    params = lock["transform"]
    raw, q, f = relpredict.forecast(d, base, nets, point, aux, params["design"]["scope"])
    raw.update(tilt(q))
    a = widthmodel.apply(q, f, params)
    raw.update({"transfer_" + k: v for k, v in xp.summarize(a).items() if k != "median"})
    if reference_error is not None:
        err = np.broadcast_to(np.asarray(reference_error, float), (len(q),))
        obs = it.quantiles(a, err)
        for j, tag in enumerate(("05", "16", "84", "95")):
            raw["comparison_q" + tag] = obs[:, j]
        raw["reference_error"] = err
    return raw, q, a


def measure_many(requests, allow_extrapolation=False, quantiles=False, reference_error=None):
    requests = list(requests)
    if not requests:
        return []
    if reference_error is not None and (
        np.ndim(reference_error) or not np.isfinite(reference_error) or reference_error < 0.0
    ):
        raise ValueError("Use one nonnegative finite reference error in km/s")
    if len(requests) > 96:
        return [
            row
            for j in range(0, len(requests), 96)
            for row in measure_many(
                requests[j : j + 96], allow_extrapolation, quantiles, reference_error
            )
        ]
    rows = []
    inputs = []
    idx = []
    for path, z in requests:
        path = Path(path)
        z = float(z)
        if not np.isfinite(z) or z <= 0.0:
            raise ValueError("Invalid redshift")
        outside = not 0.01 <= z <= 0.90
        if outside and not allow_extrapolation:
            raise ValueError("Redshift outside 0.01 to 0.90")
        path_check(path)
        v = data17.observed(path, z)
        row = {
            "file": path.name,
            "redshift": z,
            "status": "unsupported",
            "outside_training_redshift": outside,
            "within_application_redshift": 0.01 <= z <= 0.055,
            "strict20": False,
            "quality_reason": "unsupported",
        }
        if v["supported"]:
            idx.append(len(rows))
            inputs.append(v)
        rows.append(row)
    if not inputs:
        return rows
    d = {k: np.stack([x[k] for x in inputs]) for k in FIELDS}
    t, q, a = estimate(d, reference_error)
    for j, i in enumerate(idx):
        row = rows[i]
        row["nwin"] = int(t["nwin"][j])
        if row["nwin"] == 0:
            continue
        row.update({k: v[j].item() for k, v in t.items()})
        row["status"] = "extrapolation" if row["outside_training_redshift"] else "measured"
        if row["status"] == "measured":
            attach(row, requests[i][0], inputs[j], q[j], xp.GRID)
        else:
            row["quality_reason"] = "extrapolation"
        if quantiles:
            row.update(
                probability=xp.GRID.tolist(),
                quantiles=q[j].tolist(),
                transfer_quantiles=a[j].tolist(),
            )
    return rows


@lru_cache(maxsize=1)
def loader():
    config = json.loads((MODELS / "parameters.json").read_text())
    base = config["base"]
    point = config["point"]
    nets = xmix.load_models(base, lambda key: MODELS / (key + ".pt"))
    aux = relpredict.load(point, lambda key, kind: MODELS / (key + "." + kind))
    return base, nets, point, config, aux
