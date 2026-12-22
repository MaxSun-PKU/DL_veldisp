"""Regression tests for the public calibration and the matched ODR fits."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

import dl_veldisp as dv
from dl_veldisp.calibration import quality


class CalibrationTest(unittest.TestCase):
    def test_boundaries(self):
        limit = 0.2 / np.log(10.0)
        for plate in ("good", "marginal"):
            self.assertTrue(quality(2, plate, limit)[0])
            self.assertFalse(quality(2, plate, limit + 1e-8)[0])
        self.assertFalse(quality(1, "good", 0.04)[0])
        self.assertEqual(quality(2, "bad", 0.04), (False, "bad_plate"))
        self.assertFalse(quality(2, "unknown", 0.04)[0])
        self.assertFalse(quality(2, "good", np.nan)[0])

    def test_spectrum_and_plate(self):
        with tempfile.TemporaryDirectory() as folder:
            spectra = [(dv.example_file(), 0.08)]
            for plate in ("good", "bad"):
                target = Path(folder) / f"{plate}.fits"
                with fits.open(dv.example_file()) as hdus:
                    col = fits.Column(name="PLATEQUALITY", format="8A", array=[plate])
                    hdus.append(fits.BinTableHDU.from_columns([col]))
                    hdus.writeto(target)
                spectra.append((target, 0.08))
            rows = dv.measure_many(spectra)
            self.assertEqual([r["strict20"] for r in rows], [False, True, False])
            self.assertEqual(
                [r["quality_reason"] for r in rows], ["unknown_plate", "pass", "bad_plate"]
            )
            for r in rows:
                self.assertFalse(r["within_application_redshift"])
                self.assertAlmostEqual(r["sx_cal"], 0.07524731, delta=0.003)
                self.assertAlmostEqual(r["fractional_error"], np.log(10.0) * r["sx_cal"])
                self.assertAlmostEqual(
                    r["sigma_star"] ** 2, r["sigma_lower"] * r["sigma_upper"]
                )
                self.assertEqual(r["clean_n"], 4)
                self.assertEqual(len(r["clean_lines"].split(",")), 4)

    def test_paper(self):
        table = dv.paper_sample()
        self.assertEqual(len(table), 463)
        self.assertEqual(table["expanded"].sum(), 397)
        self.assertEqual(table["selected"].sum(), 376)
        self.assertEqual(table["common"].sum(), 373)
        self.assertEqual((table["selected"] & (table["sigma"] < 80)).sum(), 54)
        self.assertFalse((table["selected"] & table["calibration_overlap"]).any())
        self.assertTrue(np.array_equal(table["common"], table["selected"] & table["pp_use"]))
        reference = {
            ("primary", "network"): (376, 6.421224, 2.893114),
            ("paired", "network"): (373, 6.414432, 2.923865),
            ("paired", "pPXF"): (373, 6.480222, 2.668104),
            ("before", "network"): (437, 6.385839, 3.324267),
            ("before", "pPXF"): (437, 6.466079, 2.982679),
            ("absorption", "network"): (393, 6.413210, 3.036137),
            ("absorption", "pPXF"): (393, 6.483824, 2.747311),
        }
        for row in dv.paper_fits():
            n, alpha, beta = reference.pop((row["sample"], row["method"]))
            self.assertEqual(row["n"], n)
            self.assertAlmostEqual(row["alpha100"], alpha, delta=2.0e-5)
            self.assertAlmostEqual(row["slope"], beta, delta=2.0e-5)
        self.assertFalse(reference)
