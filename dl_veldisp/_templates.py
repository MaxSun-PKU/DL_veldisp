"""Make the stellar filters from the provider's public E-MILES table.

The SDSS spectra and inferred dispersions stay on the user's computer.
Only the E-MILES data file is requested, once per cache.
"""

import hashlib
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
from scipy.interpolate import CubicSpline

PROVIDER = "https://raw.githubusercontent.com/micappe/ppxf_data/ee81d141a350a852833948a68af9ca194cde2e8e/spectra_emiles_9.0.npz"
GRID = Path(__file__).resolve().parent / "_engine" / "grid.npz"
TABLES = ("filters.npz", "pooled_filters.npz", "stellar_modes.npz")
C_KMS = 299792.458
FWHM_TO_SIGMA = 1.0 / np.sqrt(8.0 * np.log(2.0))
N_Z, N_AGE = 6, 24
SIGMA_MIN = 30.0
OVERSAMPLE = 3
WAVE_LO, WAVE_HI = 3600.0, 8840.0
EMILES_SHA256 = "6a1b1a70db4d95f67afe0adbe254f111eb2b50412b9f311714c54ffba18c6f0e"
BASENAME = "spectra_emiles_9.0.npz"
BROAD = np.array(
    [
        0.0,
        22.0,
        37.0,
        52.0,
        68.0,
        85.0,
        105.0,
        128.0,
        155.0,
        187.0,
        223.0,
        267.0,
        320.0,
        382.0,
        455.0,
        542.0,
        638.0,
        730.0,
    ]
)


def cache_dir():
    parent = Path(os.environ.get("DL_VELDISP_CACHE", Path.home() / ".cache" / "dl_veldisp"))
    return parent.expanduser().resolve() / "emiles-9.0-v1"


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ready(root):
    manifest = root / "checksums.txt"
    if not manifest.is_file():
        return False
    return all((root / n).is_file() for n in TABLES) and manifest.read_text().splitlines() == [
        _digest(root / n) + "  " + n for n in TABLES
    ]


def prepare(source=None, *, download=True):
    """Build and check the three template tables. Pass a local E-MILES file for offline use."""
    root = cache_dir()
    if source is None and _ready(root):
        return root
    root.mkdir(parents=True, exist_ok=True)
    explicit = source or os.environ.get("DL_VELDISP_EMILES")
    offline = os.environ.get("DL_VELDISP_OFFLINE", "0").casefold() in {
        "true",
        "1",
        "yes",
    }
    with TemporaryDirectory(dir=root) as directory:
        tmp = Path(directory)
        if explicit:
            path = Path(explicit).expanduser().resolve()
        elif (root / BASENAME).is_file() and _digest(root / BASENAME) == EMILES_SHA256:
            path = root / BASENAME
        elif not download or offline:
            raise FileNotFoundError(
                "No cached E-MILES table. Pass prepare('/path/to/spectra_emiles_9.0.npz') or run dl-veldisp prepare --emiles FILE."
            )
        else:
            path = tmp / BASENAME
            try:
                with urlopen(PROVIDER, timeout=90) as r, path.open("wb") as stream:
                    shutil.copyfileobj(r, stream)
            except (OSError, URLError) as exc:
                raise OSError(
                    f"Cannot download {PROVIDER}. Download it separately and use dl-veldisp prepare --emiles FILE."
                ) from exc
        if _digest(path) != EMILES_SHA256:
            raise ValueError(f"Expected the unmodified {BASENAME} from {PROVIDER}")
        if path == tmp / BASENAME:
            path = path.replace(root / BASENAME)
        with np.load(GRID, allow_pickle=False) as grid:
            wave = grid["wave"].astype("f8")
            native, raw, sig, z, ages = _native(path)
            np.testing.assert_allclose(np.interp(wave, native, sig), grid["sig"], atol=1.0e-6)
            sigma = grid["sig"].copy()
        data = _library(wave, native, raw, z, ages)
        _local(tmp / TABLES[0], wave, data, sigma)
        _pooled(tmp / TABLES[1], wave, data)
        _modes(tmp / TABLES[2], wave, data, sigma)
        hashes = tmp / "checksums.txt"
        hashes.write_text("".join(_digest(tmp / n) + "  " + n + "\n" for n in TABLES))
        for name in TABLES:
            (tmp / name).replace(root / name)
        hashes.replace(root / hashes.name)
    return root


def table(name):
    if name not in TABLES:
        raise ValueError(name)
    return cache_dir() / name


def air_to_vac(wave_air):
    """Ciddor (1996) refractive index of standard air in the optical."""
    air = np.asarray(wave_air, dtype=float)
    s2 = (1.0e4 / air) ** 2
    return air * (1.0 + 0.05792105 / (238.0185 - s2) + 0.00167917 / (57.362 - s2))


def _native(source):
    if hashlib.sha256(source.read_bytes()).hexdigest() != EMILES_SHA256:
        raise ValueError(
            "Unexpected E-MILES file. Check units, wavelength reference, LSF and grid before use."
        )
    with np.load(source, allow_pickle=False) as data:
        ages = data["ages"][:N_AGE]
        metals = data["metals"]
        air = data["lam"]
        fwhm = data["fwhm"]
        use = (air >= 3541.0) & (air < 8950.0) & np.isclose(fwhm, 2.51)
        spectra = data["templates"][use, :N_AGE, :]
    if (
        spectra.shape[1:] != (N_AGE, N_Z)
        or ages[-1] > 13.5
        or np.max(np.diff(air[use])) > 1.0
        or not np.all(np.isfinite(spectra))
    ):
        raise ValueError("Unexpected E-MILES grid or missing optical samples")
    vac = air_to_vac(air[use])
    jac = np.gradient(vac, air[use])
    # Conserve L_lambda d(lambda) when converting from air to vacuum wavelengths.
    density = (spectra / jac[:, None, None]).transpose(2, 1, 0).reshape(N_Z * N_AGE, -1)
    sig = C_KMS * FWHM_TO_SIGMA * fwhm[use] * jac / vac
    return vac, density, sig, metals, ages


def _library(w, native_w, raw, z, ages):
    if w.size < 2 or not np.all(w > 0) or not np.all(np.diff(w) > 0):
        raise ValueError("Require strictly increasing positive wavelengths")
    step = np.log(w[-1] / w[0]) / (len(w) - 1)
    if np.max(np.abs(np.diff(np.log(w)) / step - 1)) > 0.005:
        raise ValueError("Use a logarithmic wavelength grid")
    good = (w >= native_w[0]) & (w <= native_w[-1])
    norm = (w > 5050) & (w < 5150)
    if not norm.any():
        raise ValueError("The synthesis grid must cover the 5100 A normalization band")
    # Oversampled grid with native optical shoulders, aligned to coarse bin centers.
    dx = step / OVERSAMPLE
    first = int(np.ceil(np.log(native_w[0] / w[0]) / dx))
    last = int(np.floor(np.log(native_w[-1] / w[0]) / dx))
    dense_w = w[0] * np.exp(dx * np.arange(first, last + 1))
    dense = CubicSpline(native_w, raw, axis=1, extrapolate=False)(dense_w)
    loc = np.arange(len(w)) * OVERSAMPLE - first
    good &= (loc >= 0) & (loc < dense_w.size)
    dense /= np.median(dense[:, loc[norm]], axis=1)[:, None]
    if not np.all(np.isfinite(dense)):
        raise ValueError("Nonfinite template data")
    dense = np.ascontiguousarray(dense, dtype=np.float32)
    return z.astype(np.float32), ages.astype(np.float32), dense, loc, C_KMS * step


def _local(path, w, data, sigma):
    from scipy.ndimage import gaussian_filter1d

    Z, age, dense, ix, dv = data
    ob = np.tile(age, len(Z))
    mz = np.repeat(Z, len(age))
    mask = np.array(
        [
            (ob >= 2.5) & (mz >= -0.71 - 1e-4),
            (ob >= 0.2) & (ob <= 1.3) & (mz >= -0.71 - 1e-4),
        ]
    )
    assert (mask.sum(1) > 5).all()
    base = np.stack([dense[m].mean(0, dtype="f8") for m in mask])
    # No stationary convolution is applied to the observation. The table
    # stores the response of two different rest-frame stellar mixtures.
    grid = []
    for v in BROAD:
        model = (
            gaussian_filter1d(base, v * OVERSAMPLE / dv, axis=1, truncate=5.0)
            if v > 0
            else base
        )
        out = np.zeros((len(model), len(w)))
        use = (ix >= 0) & (ix < model.shape[1])
        out[:, use] = model[:, ix[use]]
        grid.append(out)
    tbl = np.stack(grid, 1).astype("f4")
    a = {
        "wave": w,
        "template_sigma": sigma,
        "dv": dv,
        "bank": tbl,
        "ages": age,
        "metal": Z,
        "mix": mask,
        "emiles_sha": EMILES_SHA256,
    }
    np.savez(path, **a)


def _pooled(path, w, data):
    from scipy.ndimage import gaussian_filter1d

    Z, age, dense, ix, dv = data
    metal = np.repeat(Z, len(age))
    time = np.tile(age, len(Z))

    def pop(m, a, sm=0.24, sa=0.19):
        u = np.exp(-0.5 * (((metal - m) / sm) ** 2 + (np.log10(time / a) / sa) ** 2))
        return (u / u.sum()).astype("f8")

    weights = np.stack(
        [
            pop(0.16, 9.0),
            pop(-0.26, 7.0),
            pop(-0.86, 7.0, 0.35, 0.3),
            pop(0.06, 2.7),
            pop(-0.12, 1.0),
            pop(-0.15, 0.35),
            0.62 * pop(0.12, 9.0) + 0.38 * pop(-0.12, 0.6),
            0.40 * pop(-0.4, 6.0) + 0.60 * pop(-0.56, 1.4),
        ]
    )
    base = weights @ dense
    models = np.stack(
        [
            (
                gaussian_filter1d(base, v * OVERSAMPLE / dv, axis=1, truncate=5.0)
                if v > 0
                else base
            )[:, ix]
            for v in BROAD
        ],
        1,
    )
    np.savez(
        path,
        template=models.astype("f4"),
        metal=metal,
        age=time,
        weights=weights,
        wavelength=w,
        sha256=EMILES_SHA256,
    )


def _modes(path, W, data, sigma):
    Z, ages, dense, loc, dv = data
    # 20 distinct SSPs. No empirical dispersion or mixture weight in this basis.
    metal, age = np.meshgrid([-0.71, -0.40, 0.0, 0.22], [0.10, 0.50, 1.58, 5.0, 12.59])
    inds = [
        np.argmin(abs(m - Z)) * len(ages) + np.argmin(abs(a - ages))
        for m, a in zip(metal.flat, age.flat)
    ]
    assert len(set(inds)) == 20
    z = dense[inds].astype("f8")
    assert np.ptp(np.diff(loc)) == 0
    src = {
        "z": z.astype("f4"),
        "loc": loc,
        "step": dv / OVERSAMPLE,
        "oversample": OVERSAMPLE,
        "variance": np.geomspace(32.0**2, 32.0**2 + 800.0**2, 40) - 32.0**2,
        "template": sigma,
        "ages": np.tile(ages, len(Z))[inds],
        "metal": np.repeat(Z, len(ages))[inds],
        "wave": W,
        "source": EMILES_SHA256,
    }
    np.savez_compressed(path, **src)
