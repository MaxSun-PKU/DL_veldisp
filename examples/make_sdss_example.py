"""Make a small, purely analytic spectrum for the SDSS reader and notebooks.

Run with python examples/make_sdss_example.py example.fits.
The absorption and emission strengths are illustrative. This is a file-format
example, not a mock drawn from the research training or test distribution.
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits

C_KMS = 299792.458


def make_file(output, seed=50214, *, z=0.08, sigma=150.0):
    rng = np.random.default_rng(seed)
    loglam = 3.579 + np.arange(3870, dtype=float) * 1.0e-4
    wave = 10.0**loglam
    rest = wave / (1 + z)
    inst = 68.0 + 14.0 * np.exp(-0.5 * ((wave - 4000.0) / 1050.0) ** 2)
    dv = C_KMS * np.log(10.0) * 1.0e-4

    def line(center, width, ew):
        # Rest-frame equivalent width in angstroms, dispersion in km/s.
        std = center * np.hypot(width, inst) / C_KMS
        return ew * np.exp(-0.5 * ((rest - center) / std) ** 2) / (np.sqrt(2.0 * np.pi) * std)

    # Approximate a break at 4000 A and a few stellar blends on a red continuum.
    continuum = (rest / 5100.0) ** 0.16 * (0.76 + 0.24 / (1.0 + np.exp((4010.0 - rest) / 48.0)))
    absorption = [
        (3751.2, 0.8),
        (3771.7, 1.1),
        (3805.0, 1.1),
        (3836.5, 1.6),
        (3861.2, 1.0),
        (3889.8, 1.8),
        (3934.8, 3.6),
        (3969.6, 3.1),
        (4046.9, 1.0),
        (4102.9, 1.7),
        (4227.9, 1.8),
        (4272.8, 1.2),
        (4299.4, 1.6),
        (4305.0, 1.7),
        (4310.5, 1.6),
        (4341.7, 2.0),
        (4384.8, 1.9),
        (4406.1, 1.1),
        (4532.9, 1.2),
        (4669.3, 0.8),
        (4862.7, 1.5),
        (5019.8, 0.7),
        (5170.1, 1.1),
        (5174.1, 1.4),
        (5185.0, 2.2),
        (5228.7, 0.9),
        (5271.8, 2.0),
        (5336.5, 2.1),
        (5407.0, 1.1),
        (5701.2, 0.8),
        (5893.2, 1.7),
        (5898.7, 1.5),
        (6163.9, 0.8),
        (6440.9, 0.7),
        (6496.9, 1.3),
        (8500.4, 2.4),
        (8544.4, 3.4),
        (8664.5, 2.9),
    ]
    galaxy = continuum * (1.0 - sum(line(c, sigma, a) for c, a in absorption))
    agn = (rest / 5100.0) ** -1.5
    for c, width, a in [
        (4341.7, 1550, 10.0),
        (4862.7, 1650, 26.0),
        (6564.6, 1500, 105.0),
        (4862.7, 180, 1.3),
        (4960.3, 190, 3.0),
        (5008.2, 190, 9.0),
        (6549.9, 160, 1.0),
        (6564.6, 160, 3.0),
        (6585.3, 160, 3.0),
        (6718.3, 160, 1.1),
        (6732.7, 160, 1.0),
    ]:
        agn += line(c, width, a)
    error = 0.018 * (1.0 + 0.45 * ((wave - 6200) / 2400.0) ** 2)
    flux = 0.63 * galaxy + 0.37 * agn + rng.normal(size=len(wave)) * error
    mask = np.zeros(len(wave), dtype="i4")
    mask[(abs(wave - 5578.0) < 6.0) | (abs(wave - 6302.0) < 5.0)] = 1
    columns = {
        "loglam": loglam,
        "flux": flux,
        "ivar": error**-2,
        "wdisp": inst / dv,
        "and_mask": mask,
    }
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column(name=k, format="J" if k == "and_mask" else "E", array=v)
            for k, v in columns.items()
        ],
        name="COADD",
    )
    header = fits.Header()
    header["SYNTHET"] = True
    header["Z"] = z
    header["SIGSTAR"] = (sigma, "Illustrative stellar line dispersion, km/s")
    header["NOISESD"] = seed
    fits.HDUList([fits.PrimaryHDU(header=header), table]).writeto(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    make_file(parser.parse_args().output)
