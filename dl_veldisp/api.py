"""Public measurement interface. All velocities are in km/s."""

import hashlib
import json
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ._templates import prepare

HERE = Path(__file__).resolve().parent


def example_file():
    """A synthetic SDSS-format COADD file with systemic redshift 0.08."""
    return HERE / "examples/example.fits"


def model_info():
    """Identify the loaded model and its stellar windows without starting a fit."""
    row = json.loads((HERE / "weights/parameters.json").read_text())
    return {
        "name": row["model"],
        "calibration": "local64-keck89-v1",
        "networks": len(list((HERE / "weights").glob("*.pt"))),
        "windows": 14 if row["model"].endswith("-Ha") else 12,
    }


@lru_cache(maxsize=1)
def _initialize():
    for name, expected in json.loads((HERE / "checksums.json").read_text()).items():
        src = HERE / name
        if not src.is_file() or hashlib.sha256(src.read_bytes()).hexdigest() != expected:
            raise ValueError(
                f"Missing or incompatible model asset {name}. Reinstall this release."
            )
    prepare()
    from ._engine import predict222

    return predict222


@contextmanager
def _runtime():
    """Avoid excessive CPU threading on the short local fits. Restore the prior limits."""
    import torch

    before = torch.get_num_threads()
    try:
        if before != 1:
            torch.set_num_threads(1)
        with threadpool_limits(limits=1, user_api="blas"):
            yield _initialize()
    finally:
        if before != 1:
            torch.set_num_threads(before)


def measure(path, z, *, quantiles=False, reference_error=None, allow_extrapolation=False):
    """Measure one observed-frame SDSS spectrum, given its systemic redshift.

    For a measured spectrum, use sx_cal (dex) and strict20 for the paper cuts.
    The internal and transfer quantiles remain available as diagnostics. Supply reference_error only
    when comparing with a separate measurement of known formal uncertainty.
    """
    return measure_many(
        [(path, z)],
        quantiles=quantiles,
        reference_error=reference_error,
        allow_extrapolation=allow_extrapolation,
    )[0]


def measure_many(requests, *, quantiles=False, reference_error=None, allow_extrapolation=False):
    """Measure (path, z) pairs in order, including a status for unsupported spectra."""
    pairs = list(requests)
    if not pairs:
        return []
    with _runtime() as api:
        return api.measure_many(
            pairs,
            allow_extrapolation=allow_extrapolation,
            quantiles=quantiles,
            reference_error=reference_error,
        )


def profile(path, z, *, branch="F_extra"):
    """Return rest-frame pixels and the fit mask for one branch of the ensemble.

    F_extra uses fixed cuts. F_spectra and F_precise also downweight probable
    emission. The returned mask describes the template comparison in that
    branch, before the final combination of the networks.
    """
    if branch not in ("F_extra", "F_spectra", "F_precise"):
        raise ValueError("Choose F_extra, F_spectra or F_precise")
    if not np.isfinite(z) or z <= 0:
        raise ValueError("Supply a positive systemic redshift")
    with _runtime() as api:
        from ._engine import data17, inspect221, lensencode

        api.path_check(path)
        raw = data17.observed(Path(path), float(z))
        data = {k: raw[k][None, :] for k in api.FIELDS}
        weighted, tag = lensencode.reweight(data, branch)
        info = inspect221.pixels(weighted, tag)
        ratio = np.divide(
            weighted["ivar"][0],
            raw["ivar"],
            out=np.zeros_like(raw["ivar"]),
            where=raw["ivar"] > 0,
        )
        return {
            "wave": data17.W.copy(),
            "flux": raw["flux"].copy(),
            "valid": raw["valid"].astype(bool),
            "ivar": raw["ivar"].copy(),
            "lsf": raw["lsf"].copy(),
            "used": info["used"][0],
            "window": info["window"],
            "weight_fraction": info["capped"][0] * ratio,
            "nwin": int(info["windows"][0].sum()),
        }


def self_test():
    """Verify the packaged spectrum and a published numerical example."""
    expected = json.loads((HERE / "examples/expected.json").read_text())
    row = measure(example_file(), 0.08)
    if row["status"] != "measured":
        raise RuntimeError("Example spectrum was rejected")
    for key, value in expected.items():
        # Template interpolation, NNLS and BLAS can differ slightly by platform.
        tolerance = {"nwin": 0, "clean_n": 0, "sx_cal": 0.003, "fractional_error": 0.007}.get(
            key, 0.15
        )
        if abs(row[key] - value) > tolerance or not np.isfinite(row[key]):
            raise ValueError(f"Example {key} = {row[key]:.5f}, expected {value:.5f}")
    if row["strict20"] or row["quality_reason"] != "unknown_plate":
        raise ValueError("Synthetic example should fail the plate quality requirement")
    return {
        key: row[key]
        for key in (
            "file",
            "status",
            "sigma_star",
            "q16",
            "q84",
            "nwin",
            "sx_cal",
            "fractional_error",
            "clean_n",
            "strict20",
            "quality_reason",
        )
    }
