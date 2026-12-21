"""Training on mocks that differ only in stellar line width.

One row is one pair. The two spectra must share stellar populations, redshift,
nuclear light, observing conditions and the noise realization. Do not use
two visits of the same galaxy as such a pair.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .api import _runtime, prepare
from .training import KEYS, _features, _labels


@dataclass
class Pairs:
    features: dict
    sigma: np.ndarray
    velocity: np.ndarray | None
    group: np.ndarray
    sensitivity: np.ndarray
    host_sn: np.ndarray
    branch: str = "F_extra"


def _sensitivity(data, sigma):
    """Noise-scaled change in the line pattern for a 100 km/s change in width."""
    from ._engine import windows22 as w

    weight = w.protect(data, "red")["ivar"]
    active = w.valid_counts(data, "red")
    value = np.zeros(len(sigma) // 2)
    for j in range(active.shape[1]):
        ix, design = w.design("red", j)
        wt = np.minimum(weight[::2, ix], weight[1::2, ix]).astype(float)
        wt[~active[::2, j]] = 0.0
        diff = data["flux"][1::2, ix].astype(float) - data["flux"][::2, ix]
        mat = design.T @ (wt[:, :, None] * design)
        reg = (
            np.eye(design.shape[1])[None] * (1.0e-9 * np.maximum(wt.sum(1), 1.0))[:, None, None]
        )
        beta = np.linalg.solve(mat + reg, ((wt * diff) @ design)[:, :, None]).squeeze(-1)
        value += (wt * (diff - beta @ design.T) ** 2).sum(1)
    return np.sqrt(value) * 100.0 / (sigma[1::2] - sigma[::2])


def _build(data, sigma, velocity, group, host_sn, branch="F_extra"):
    sigma = np.asarray(sigma, "f4")
    velocity = None if velocity is None else np.repeat(np.asarray(velocity, "f4"), 2)
    _labels(sigma, velocity)
    if (sigma[::2] >= sigma[1::2]).any():
        raise ValueError("Require sigma_lo < sigma_hi in each pair")
    for k in ("lsf", "valid", "ivar"):
        if not np.array_equal(data[k][::2], data[k][1::2]):
            raise ValueError(f"Matched spectra must share {k}")
    host_sn = np.asarray(host_sn)
    if not np.isfinite(host_sn).all() or (host_sn <= 0.0).any():
        raise ValueError("Check host_fraction and target_snr")
    sens = _sensitivity(data, sigma)
    if not np.isfinite(sens).all():
        raise ValueError("Nonfinite pair sensitivity")
    return Pairs(
        _features(data, branch), sigma, velocity, np.asarray(group, str), sens, host_sn, branch
    )


def demo(n=48, *, seed=101, branch="F_extra"):
    """Generate n pairs, sharing the random noise within each pair."""
    from scipy.ndimage import gaussian_filter1d, shift

    if n < 1:
        raise ValueError("Provide at least one pair")
    rng = np.random.default_rng(seed)
    with _runtime():
        with np.load(prepare() / "filters.npz") as f:
            wave = f["wave"]
            dv = float(f["dv"])
            base = f["bank"][:, 0]
            lsf = f["template_sigma"]
        sn = rng.uniform(10.0, 60.0, n)
        host = rng.uniform(0.10, 0.80, n)
        vel = rng.normal(0.0, 35.0, n)
        widths = np.column_stack((rng.uniform(55.0, 135.0, n), rng.uniform(175.0, 315.0, n)))
        flux = []
        for s, v, h, p in zip(widths, vel, host, sn):
            a = rng.uniform(0.5, 1.0)
            star = a * base[0] + (1.0 - a) * base[1]
            nucleus = (wave / 5100.0) ** rng.uniform(-1.9, -0.5)
            for center, amp in ((4862.7, 0.5), (6564.6, 1.7)):
                u = 299792.458 * np.log(wave / center)
                nucleus += amp * np.exp(-0.5 * (u / rng.uniform(900.0, 2600.0)) ** 2)
            common = (1.0 - h) * nucleus + rng.normal(0, 1.0 / p, len(wave))
            for width in s:
                galaxy = shift(
                    gaussian_filter1d(star, width / dv), v / dv, order=3, mode="nearest"
                )
                flux.append(h * galaxy + common)
        flux = np.asarray(flux, "f4")
        data = {
            "flux": flux,
            "lsf": np.broadcast_to(lsf, flux.shape).astype("f4"),
            "valid": np.ones_like(flux, bool),
            "ivar": np.broadcast_to(np.repeat(sn**2, 2)[:, None], flux.shape).astype("f4"),
        }
        return _build(
            data,
            widths.ravel(),
            vel,
            [f"mock-pair-{seed}-{i}" for i in range(n)],
            host * sn,
            branch,
        )


def read_manifest(path, *, branch="F_extra"):
    """Load a separate, training-only CSV with one two-spectrum mock per row."""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        cols = set(reader.fieldnames or [])
        needed = {
            "file_lo",
            "file_hi",
            "sigma_lo",
            "sigma_hi",
            "z",
            "group",
            "host_fraction",
            "target_snr",
        }
        if not needed <= cols:
            raise ValueError("Missing pair columns " + ", ".join(sorted(needed - cols)))
        rows = list(reader)
    if not rows:
        raise ValueError("No pairs in the manifest")
    result = []
    sources = set()
    with _runtime() as api:
        for j in range(0, len(rows), 32):
            group = []
            quality = []
            sigma = []
            velocity = []
            samples = []
            for row in rows[j : j + 32]:
                z = float(row["z"])
                h = float(row["host_fraction"])
                sn = float(row["target_snr"])
                if not 0.01 <= z <= 0.90 or not 0 < h <= 1 or not row["group"].strip():
                    raise ValueError("Check z, host_fraction and group")
                group.append(row["group"].strip())
                quality.append(h * sn)
                if "velocity" in cols:
                    velocity.append(float(row["velocity"]))
                for part in ("lo", "hi"):
                    src = (path.parent / row["file_" + part]).resolve()
                    if src in sources:
                        raise ValueError("Repeated FITS path in pairs")
                    sources.add(src)
                    api.path_check(src)
                    x = api.data17.observed(src, z)
                    if not x["supported"]:
                        raise ValueError(f"Insufficient coverage in {src}")
                    samples.append(x)
                    sigma.append(float(row["sigma_" + part]))
            block = {k: np.stack([x[k] for x in samples]) for k in api.FIELDS}
            result.append(_build(block, sigma, velocity or None, group, quality, branch))

    def cat(key):
        return np.concatenate([getattr(batch, key) for batch in result])

    return Pairs(
        {k: np.concatenate([b.features[k] for b in result]) for k in KEYS},
        cat("sigma"),
        cat("velocity") if "velocity" in cols else None,
        cat("group"),
        cat("sensitivity"),
        cat("host_sn"),
        branch,
    )


def weights(data, sample):
    """Match the F_extra_paired dispersion-response coefficients."""
    if data.branch != sample.branch:
        raise ValueError("Use the same pixel weights for the paired and unpaired spectra")
    if set(data.group) & set(sample.group[sample.split != "train"]):
        raise ValueError("Paired training data overlap validation or test groups")
    if (sample.velocity is None) != (data.velocity is None):
        raise ValueError("Supply velocity labels in both manifests or neither")
    u = data.sensitivity**2
    strength = (u / (u + 2.9**2)) ** 2 * np.clip((data.host_sn - 1.75) / 4.0, 0.0, 1.0)
    return torch.from_numpy(np.column_stack([strength, u]).astype("f4"))


def order(n, pairs):
    ordinary = torch.randperm(n)
    if n % 2:
        ordinary = torch.cat([ordinary, ordinary[:1]])
    blocks = torch.cat([ordinary, torch.arange(n, n + 2 * pairs)]).reshape(-1, 2)
    return blocks[torch.randperm(len(blocks))].reshape(-1)


def penalty(out, truth, stats):
    """Response and mean-bias losses for matched spectra. Shared with F_extra_paired."""
    logits, mu, scale, _, _ = out

    def entropy(t):
        p = t.clamp(1.0e-7, 1.0 - 1.0e-7)
        return -(p * p.log() + (1.0 - p) * (1.0 - p).log())

    hi = torch.sigmoid((700.0 - mu) / scale)
    lo = torch.sigmoid((30.0 - mu) / scale)
    estimate = (logits.softmax(1) * (mu + scale * (entropy(lo) - entropy(hi)) / (hi - lo))).sum(
        1
    )
    err = estimate - truth
    delta = err[1::2] - err[::2]
    step = truth[1::2] - truth[::2]
    g, u = stats.T
    norm = g.sum() + 1.0
    loss = ((torch.sqrt(delta**2 + 225.0) - 15.0) * g).sum() / (norm * 45.0)
    mean = ((delta - step * (u / (u + 1.0) - 1.0)) * g).sum() / norm
    moderate = g * (25.0 / (25.0 + u)) ** 2
    mid = ((delta - step * (u / (u + 2.0) - 1.0)) * moderate).sum() / (moderate.sum() + 2.0)
    return 0.20 * loss + 0.12 * ((mean / 35.0) ** 2 + (mid / 35.0) ** 2)
