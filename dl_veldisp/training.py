"""Train one dispersion network on labeled spectra, without touching the release.

Choose the fixed mask or one of the two sets of learned pixel weights.
Each option uses the published six-component network. A trained
member has its own likelihood and normalization. It does not inherit any
of the ensemble's calibrations.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .api import _runtime, model_info, prepare

BRANCHES = ("F_extra", "F_spectra", "F_precise")
KEYS = ("x", "meta", "surface")
CONFIG = {
    "mode": "full",
    "surface": True,
    "local": True,
    "hidden": 96,
    "depth": 192,
    "drop": 0.06,
}


@dataclass
class Sample:
    """Features and labels for a set of spectra. Units are km/s."""

    features: dict
    sigma: np.ndarray
    velocity: np.ndarray | None
    group: np.ndarray
    split: np.ndarray
    branch: str = "F_extra"

    def subset(self, role):
        ids = self.split == role
        if not ids.any():
            raise ValueError(f"No examples for split {role!r}")
        return Sample(
            {k: v[ids] for k, v in self.features.items()},
            self.sigma[ids],
            None if self.velocity is None else self.velocity[ids],
            self.group[ids],
            self.split[ids],
            self.branch,
        )


def _features(data, branch="F_extra"):
    from ._engine import lensencode

    if branch not in BRANCHES:
        raise ValueError(f"Choose one of {BRANCHES}")
    feat = lensencode.pair(data, branch)
    if (np.sum(feat["x"][:, :, 0] > 0, axis=1) == 0).any():
        raise ValueError("No usable absorption window in at least one input spectrum")
    return {k: feat[k] for k in KEYS}


def _split(groups, splits, seed):
    """Allocate entire groups together. Honor an explicit manifest split."""
    labels = np.unique(groups)
    if len(labels) < 2 or "" in labels:
        raise ValueError("Provide at least two distinct, nonempty object groups")
    if splits is None:
        n = max(1, round(0.2 * len(labels)))
        val = np.random.default_rng(seed).permutation(labels)[:n]
        return np.where(np.isin(groups, val), "val", "train")
    splits = np.asarray(splits, str)
    if splits.shape != groups.shape or not {"train", "val"} <= set(splits) <= {
        "train",
        "val",
        "test",
    }:
        raise ValueError("Use train and val in the split column. A test set is optional.")
    if len(set(zip(groups, splits))) != len(labels):
        raise ValueError("Each object group must belong to a single split")
    return splits


def _labels(sigma, velocity=None):
    if not np.isfinite(sigma).all() or np.any((sigma < 30) | (sigma > 700)):
        raise ValueError("sigma_star must lie between 30 and 700 km/s")
    if velocity is not None and not np.isfinite(velocity).all():
        raise ValueError("All velocity labels must be finite. Omit the column if unavailable.")


def _encode_rows(rows, branch="F_extra"):
    """Extract a block at a time so that raw FITS spectra need not fit in RAM."""
    with _runtime() as api:
        chunks = []
        for start in range(0, len(rows), 64):
            current = []
            for file, z in rows[start : start + 64]:
                if not np.isfinite(z) or not 0.01 <= z <= 0.9:
                    raise ValueError(f"Redshift must lie in [0.01, 0.90] for {file}")
                path = Path(file)
                api.path_check(path)
                d = api.data17.observed(path, float(z))
                if not d["supported"]:
                    raise ValueError(f"Insufficient wavelength coverage in {file}")
                current.append(d)
            chunks.append(
                _features({k: np.stack([d[k] for d in current]) for k in api.FIELDS}, branch)
            )
        if not chunks:
            raise ValueError("Provide one or more supported spectra")
        return {k: np.concatenate([f[k] for f in chunks]) for k in KEYS}


def read_manifest(manifest, *, seed=42, branch="F_extra"):
    """Read file,z,sigma_star,group with optional velocity and split columns.

    File names are relative to the CSV. Repeated observations of one object
    must share a group. If split is absent, reserve 20% of groups for validation.
    """
    manifest = Path(manifest)
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        if not {"file", "z", "sigma_star", "group"} <= fields:
            raise ValueError("The CSV needs file,z,sigma_star,group columns")
        rows = list(reader)
    if not rows:
        raise ValueError("The training CSV is empty")

    def col(k):
        return np.array([(r[k] or "").strip() for r in rows])

    groups = col("group")
    split = _split(groups, col("split") if "split" in fields else None, seed)
    sigma = col("sigma_star").astype("f4")
    velocity = col("velocity").astype("f4") if "velocity" in fields else None
    _labels(sigma, velocity)
    paths = [(manifest.parent / name).resolve() for name in col("file")]
    if len(set(paths)) != len(paths):
        raise ValueError("Each FITS file must appear only once")
    return Sample(
        _encode_rows(list(zip(paths, col("z").astype(float))), branch),
        sigma,
        velocity,
        groups,
        split,
        branch,
    )


def demo_sample(n=192, *, seed=42, branch="F_extra"):
    """Make a small, deliberately simple set of labeled spectra for a CPU test.

    Each rest-frame spectrum combines a broadened stellar population, a smooth
    nuclear continuum, Balmer emission and Gaussian noise. These spectra share
    the template library with the estimator. They cannot test accuracy on AGNs.
    """
    from scipy.ndimage import gaussian_filter1d, shift

    if n < 20:
        raise ValueError("Use at least 20 demo spectra")
    rng = np.random.default_rng(seed)
    with _runtime():
        with np.load(prepare() / "filters.npz") as f:
            wave = f["wave"]
            dv = float(f["dv"])
            templates = f["bank"][:, 0]
            lsf = f["template_sigma"]
        sig = rng.uniform(50.0, 320.0, n)
        vel = rng.normal(0, 35, n)
        flux = []
        noise = 1 / rng.uniform(20.0, 70.0, n)
        for s, v, err in zip(sig, vel, noise):
            a = rng.uniform(0.5, 1)
            t = a * templates[0] + (1 - a) * templates[1]
            host = shift(gaussian_filter1d(t, s / dv), v / dv, order=3, mode="nearest")
            nuc = (wave / 5100.0) ** rng.uniform(-1.9, -0.5)
            for center, amp in ((4862.7, 0.5), (6564.6, 1.7)):
                speed = 299792.458 * np.log(wave / center)
                nuc += amp * np.exp(-0.5 * (speed / rng.uniform(900, 2600)) ** 2)
            h = rng.uniform(0.18, 0.9)
            flux.append(h * host + (1 - h) * nuc + rng.normal(0, err, len(wave)))
        flux = np.array(flux, "f4")
        data = {
            "flux": flux,
            "ivar": np.broadcast_to(noise[:, None] ** -2, flux.shape).astype("f4"),
            "lsf": np.broadcast_to(lsf, flux.shape).astype("f4"),
            "valid": np.ones_like(flux, bool),
        }
        feats = _features(data, branch)
    groups = np.arange(n).astype(str)
    role = np.array(["train"] * n)
    order = rng.permutation(n)
    role[order[: n // 5]] = "val"
    role[order[n // 5 : 2 * (n // 5)]] = "test"
    return Sample(feats, sig.astype("f4"), vel.astype("f4"), groups, role, branch)


def fit(sample, output, *, epochs=24, batch_size=128, seed=42, lr=0.001, pairs=None):
    """Train on the train split, selecting the checkpoint with the lowest validation loss.

    Uses -log p(sigma) and, if supplied, -0.22 log p(velocity | sigma).
    Optional matched pairs add penalties on the change in dispersion.
    No test label enters the normalization, gradients or epoch selection.
    """
    from torch.optim import AdamW

    if epochs < 1 or batch_size < 1 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("epochs, batch_size and lr must be positive")
    path = Path(output)
    if path.exists():
        raise FileExistsError(f"Choose a new checkpoint name. {path} exists.")
    if sample.branch not in BRANCHES:
        raise ValueError(f"Choose one of {BRANCHES}")
    _split(np.asarray(sample.group, str), sample.split, seed)
    _labels(sample.sigma, sample.velocity)
    train, val = sample.subset("train"), sample.subset("val")
    missing = np.flatnonzero(~(train.features["x"][:, :, 0] > 0).any(axis=0))
    if len(missing):
        raise ValueError(
            f"No training example in windows {list(map(int, missing + 1))}. Add spectra with suitable coverage."
        )
    with _runtime(), torch.random.fork_rng(devices=[]):
        from ._engine import model22

        torch.random.default_generator.manual_seed(seed)
        stat = model22.statistics([train.features], "full", True)

        def tensors(s):
            x, z = model22.normalize(s.features, stat, "full", True)
            v = np.zeros_like(s.sigma) if s.velocity is None else s.velocity
            y = np.column_stack([s.sigma, v]).astype("f4")
            return tuple(torch.from_numpy(a) for a in (x, z, y))

        x, z, y = tensors(train)
        vx, vz, vy = tensors(val)
        plain_count = len(x)
        if pairs is not None:
            from . import pairs as pairing

            if batch_size % 2:
                raise ValueError("Use an even batch size for paired training")
            pair_weights = pairing.weights(pairs, sample)
            px, pz, py = tensors(pairs)
            x, z, y = (torch.cat([a, b]) for a, b in zip((x, z, y), (px, pz, py)))
        net = model22.JointNet(**CONFIG)
        optimizer = AdamW(net.parameters(), lr=lr, weight_decay=0.01)
        weight = 0.0 if sample.velocity is None else 0.22
        best = float("inf")
        history = []
        for epoch in range(1, epochs + 1):
            net.train()
            total = 0.0
            order = (
                torch.randperm(len(x))
                if pairs is None
                else pairing.order(plain_count, len(pair_weights))
            )
            for ids in order.split(batch_size):
                optimizer.zero_grad(set_to_none=True)
                out = net(x[ids], z[ids])
                loss = net.objective(out, y[ids], weight=weight)
                if pairs is not None:
                    mask = ids >= plain_count
                    if mask.any():
                        positions = (ids[mask][::2] - plain_count) // 2
                        loss = loss + pairing.penalty(
                            tuple(a[mask] for a in out),
                            y[ids[mask], 0],
                            pair_weights[positions],
                        )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
                optimizer.step()
                total += float(loss.detach()) * len(ids)
            net.eval()
            with torch.no_grad():
                score = sum(
                    float(
                        net.objective(
                            net(vx[i : i + batch_size], vz[i : i + batch_size]),
                            vy[i : i + batch_size],
                            weight=weight,
                        )
                    )
                    * len(vx[i : i + batch_size])
                    for i in range(0, len(vx), batch_size)
                ) / len(vx)
            if not np.isfinite(score):
                raise ValueError("Validation loss is nonfinite. Check the input spectra.")
            history.append(
                {"epoch": epoch, "train_loss": total / len(order), "val_loss": score}
            )
            if score < best:
                best = score
                keep = {k: a.detach().clone() for k, a in net.state_dict().items()}
                best_epoch = epoch
        result = {
            "history": history,
            "best_epoch": best_epoch,
            "train_count": len(x),
            "pairs": 0 if pairs is None else len(pair_weights),
            "val_count": len(vx),
            "velocity_weight": weight,
            "seed": seed,
            "lr": float(lr),
            "batch_size": batch_size,
            "feature_set": sample.branch,
            "base_model": model_info()["name"],
        }
        with path.open("xb") as f:
            torch.save(
                {
                    "arch": CONFIG,
                    "statistics": [torch.from_numpy(a) for a in stat],
                    "weights": keep,
                    "training": result,
                },
                f,
            )
        return result


def _load_member(checkpoint):
    d = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta = d.get("training", {})
    if (
        meta.get("base_model") != model_info()["name"]
        or meta.get("feature_set") not in BRANCHES
    ):
        raise ValueError("Use a custom training checkpoint from this model version")
    return d


def _predict_member(d, features):
    from ._engine import model22

    with _runtime(), torch.random.fork_rng(devices=[]):
        net = model22.JointNet(**d["arch"])
        net.load_state_dict(d["weights"])
        net.eval()
        stats = tuple(a.numpy() for a in d["statistics"])
        p = model22.individual(features, (net, stats))[0]
        return model22.measure(p)


def predict_features(checkpoint, features, *, branch="F_extra"):
    """Evaluate an encoded Sample or a feature dictionary with a known branch."""
    d = _load_member(checkpoint)
    if isinstance(features, Sample):
        branch, features = features.branch, features.features
    if d["training"]["feature_set"] != branch:
        raise ValueError("The input pixel weights differ from those in the checkpoint")
    return _predict_member(d, features)


def predict(checkpoint, requests):
    """Apply the saved pixel weights and custom network to (file, z) pairs."""
    data = _load_member(checkpoint)
    return _predict_member(data, _encode_rows(list(requests), data["training"]["feature_set"]))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train one stellar dispersion network on a CPU"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="file,z,sigma_star,group CSV")
    source.add_argument(
        "--demo", action="store_true", help="Use a small synthetic training set"
    )
    parser.add_argument("--pairs", type=Path, help="Training-only CSV of matched mock pairs")
    parser.add_argument("--output", type=Path, required=True, help="A new checkpoint file")
    parser.add_argument(
        "--branch",
        choices=BRANCHES,
        default="F_extra",
        help="Pixel weights used for training and inference",
    )
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args(argv)
    try:
        sample = (
            demo_sample(seed=args.seed, branch=args.branch)
            if args.demo
            else read_manifest(args.manifest, seed=args.seed, branch=args.branch)
        )
        additions = None
        if args.pairs:
            if args.demo:
                raise ValueError("Use --pairs with --manifest")
            from .pairs import read_manifest as read_pairs

            additions = read_pairs(args.pairs, branch=args.branch)
        result = fit(
            sample,
            args.output,
            pairs=additions,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        for row in result["history"]:
            print(
                "Epoch {epoch:2d}   train {train_loss:.4f}   val {val_loss:.4f}".format(**row)
            )
        print(f"Saved epoch {result['best_epoch']} to {args.output}")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Training failed. {error}\n")


if __name__ == "__main__":
    main()
