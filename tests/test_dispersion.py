"""Smoke and regression tests for the public profile estimator and training interface."""

import csv
import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from astropy.io import fits

import dl_veldisp as dv
from dl_veldisp import training as tr
from dl_veldisp.__main__ import main


class DispersionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = dv.prepare()
        cls.example = dv.example_file()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)

    def test_example(self):
        threads = torch.get_num_threads()
        r = dv.self_test()
        self.assertEqual(r["status"], "measured")
        self.assertEqual(dv.model_info()["networks"], 16)
        self.assertEqual(torch.get_num_threads(), threads)
        self.assertGreater(r["nwin"], 0)
        self.assertLessEqual(r["nwin"], dv.model_info()["windows"])

    def test_quantiles(self):
        one = dv.measure(self.example, 0.08, reference_error=8, quantiles=True)
        self.assertLess(one["q16"], one["sigma_star"])
        self.assertLess(one["sigma_star"], one["q84"])
        for kind in ["quantiles", "transfer_quantiles"]:
            values = np.array(one[kind])
            self.assertTrue(np.all(np.diff(values) >= -1.0e-6))
            self.assertAlmostEqual(
                np.interp(0.5, one["probability"], values), one["sigma_star"], places=5
            )
        self.assertIn("comparison_q84", one)
        self.assertEqual(one["reference_error"], 8)
        self.assertGreaterEqual(one["prior_span"], 0)

    def test_pixel_weights_and_balmer_core(self):
        for branch in ["F_extra", "F_spectra", "F_precise"]:
            p = dv.profile(self.example, 0.08, branch=branch)
            self.assertTrue(np.all(p["valid"][p["used"]]))
            self.assertFalse(p["used"][np.abs(p["wave"] - 6564.6) < 48].any())
            self.assertTrue(np.isfinite(p["weight_fraction"]).all())
            self.assertTrue(
                np.all((p["weight_fraction"] >= 0.0) & (p["weight_fraction"] <= 1.0001))
            )
            self.assertTrue((p["weight_fraction"][~p["used"]] == 0.0).all())

    def test_batch_and_rejection(self):
        invalid = self.path / "masked.fits"
        with fits.open(self.example, memmap=False) as hdus:
            hdus["COADD"].data["ivar"][:] = 0.0
            hdus.writeto(invalid)
        jobs = [(self.example, 0.08), (invalid, 0.08), (self.example, 0.08)]
        obs = dv.measure_many(jobs)
        self.assertEqual([r["status"] for r in obs], ["measured", "unsupported", "measured"])
        self.assertNotIn("sigma_star", obs[1])
        self.assertAlmostEqual(obs[0]["sigma_star"], obs[2]["sigma_star"], places=4)
        self.assertAlmostEqual(
            obs[0]["sigma_star"], dv.measure(*jobs[0])["sigma_star"], delta=0.02
        )
        self.assertEqual(dv.measure_many([]), [])

    def test_bad_input(self):
        for z in [0.0, np.nan, -0.1, 0.009, 0.95]:
            with self.assertRaises(ValueError):
                dv.measure(self.example, z)
        with self.assertRaises(ValueError):
            dv.measure(self.example, 0.08, reference_error=-1)
        with self.assertRaises(ValueError):
            dv.profile(self.example, 0.08, branch="unknown")
        invalid = self.path / "bad.fits"
        fits.PrimaryHDU().writeto(invalid)
        with self.assertRaisesRegex(ValueError, "COADD"):
            dv.measure(invalid, 0.08)

    def test_cli_manifest(self):
        manifest = self.example.with_name("files.csv")
        output = self.path / "catalog.csv"
        argv = ["batch", str(manifest), "--output", str(output)]
        main(argv)
        with output.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["input_file"], self.example.name)
        self.assertEqual(rows[0]["status"], "measured")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(argv)
        with redirect_stdout(io.StringIO()) as log:
            main(["demo"])
        self.assertIn("sigma_star", log.getvalue())

    def test_offline_cache(self):
        from dl_veldisp._templates import TABLES

        with patch("dl_veldisp._templates.urlopen", side_effect=AssertionError):
            self.assertTrue(all((dv.prepare(download=False) / k).is_file() for k in TABLES))
        with patch.dict(
            os.environ,
            DL_VELDISP_CACHE=str(self.path),
            DL_VELDISP_OFFLINE="1",
            DL_VELDISP_EMILES="",
        ):
            with self.assertRaises((FileNotFoundError, ValueError, RuntimeError)):
                dv.prepare()
            invalid = self.path / "wrong.npz"
            invalid.write_bytes(b"invalid")
            with self.assertRaises((ValueError, RuntimeError)):
                dv.prepare(invalid)


class TrainingTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name)

    def test_fit_reload(self):
        sample = tr.demo_sample(64)
        test = sample.subset("test")
        p = self.path / "demo.pt"
        h = tr.fit(sample, p, epochs=3, batch_size=16)
        self.assertAlmostEqual(h["velocity_weight"], 0.22)
        self.assertEqual(
            h["best_epoch"], min(h["history"], key=lambda r: r["val_loss"])["epoch"]
        )
        pred = tr.predict_features(p, test.features)
        self.assertTrue((pred["q16"] <= pred["median"]).all())
        self.assertTrue((pred["median"] <= pred["q84"]).all())
        self.assertEqual(pred["median"].shape, test.sigma.shape)
        with self.assertRaises(FileExistsError):
            tr.fit(sample, p, epochs=1)
        values = tr.predict(p, [(dv.example_file(), 0.08)])
        self.assertTrue(30.0 < values["median"][0] < 700.0)

    def test_weighted_branches(self):
        from dl_veldisp import pairs
        from dl_veldisp import training as tr

        for branch in ("F_precise", "F_spectra"):
            sample = tr.demo_sample(n=32, seed=61, branch=branch)
            extra = pairs.demo(n=8, seed=73, branch=branch)
            ckpt = self.path / (branch + ".pt")
            result = tr.fit(sample, ckpt, epochs=1, batch_size=16, pairs=extra)
            self.assertEqual(result["feature_set"], branch)
            x = tr.predict_features(ckpt, sample.subset("test"))
            self.assertTrue(np.isfinite(x["median"]).all())
            obs = tr.predict(ckpt, [(dv.example_file(), 0.08)])
            self.assertTrue(30.0 <= obs["median"][0] <= 700.0)
            with self.assertRaisesRegex(ValueError, "pixel weights"):
                tr.predict_features(ckpt, sample.features, branch="F_extra")
            extra.branch = "F_extra"
            with self.assertRaisesRegex(ValueError, "pixel weights"):
                tr.fit(sample, self.path / "unmatched.pt", epochs=1, pairs=extra)
        with self.assertRaisesRegex(ValueError, "Choose"):
            tr.demo_sample(n=20, branch="other")

    def test_training_groups(self):
        groups = np.array(["A", "B", "A", "C", "D"])
        auto = tr._split(groups, None, 42)
        self.assertEqual(auto[0], auto[2])
        with self.assertRaises(ValueError):
            tr._split(groups, ["train", "val", "test", "train", "train"], 0)
        with self.assertRaises(ValueError):
            tr._split(np.array(["A", "A"]), None, 0)
        sample = tr.demo_sample(40)
        sample.group[:] = "A"
        with self.assertRaises(ValueError):
            tr.fit(sample, self.path / "out.pt", epochs=1)

    def test_paired_response(self):
        from dl_veldisp import pairs

        data = tr.demo_sample(43)
        addition = pairs.demo(11)
        self.assertTrue((addition.sensitivity > 0).all())
        idx = pairs.order(17, 11)
        pairs_only = idx[idx >= 17].reshape(-1, 2)
        self.assertTrue(torch.all(pairs_only[:, 0] + 1 == pairs_only[:, 1]))
        p = self.path / "paired.pt"
        result = tr.fit(data, p, pairs=addition, epochs=2, batch_size=32)
        self.assertEqual(result["pairs"], 11)
        self.assertEqual(result["train_count"], len(data.subset("train").sigma) + 22)
        addition.group[0] = data.subset("val").group[0]
        with self.assertRaisesRegex(ValueError, "overlap"):
            tr.fit(data, self.path / "misassigned.pt", pairs=addition, epochs=1)

    def test_fits_training_with_and_without_pairs(self):
        from dl_veldisp import pairs
        from examples.make_sdss_example import make_file

        data = self.path / "fit.csv"
        with data.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["file", "z", "sigma_star", "group", "split"])
            for i, role in enumerate(["train", "train", "val", "test"]):
                file = self.path / f"spec-{i}.fits"
                sigma = 90.0 + i * 35.0
                make_file(file, 13 + i, z=0.04, sigma=sigma)
                writer.writerow([file.name, 0.04, sigma, i, role])
        sample = tr.read_manifest(data)
        self.assertIsNone(sample.velocity)
        self.assertEqual(sample.features["x"].shape[0], 4)
        result = tr.fit(sample, self.path / "dispersion_only.pt", epochs=2)
        self.assertEqual(result["velocity_weight"], 0.0)
        for k, width in [("lo", 80.0), ("hi", 260.0)]:
            make_file(self.path / f"{k}.fits", 55, z=0.04, sigma=width)
        extra = self.path / "pair.csv"
        extra.write_text(
            "file_lo,file_hi,sigma_lo,sigma_hi,z,group,host_fraction,target_snr\n"
            "lo.fits,hi.fits,80,260,0.04,99,0.63,50\n"
        )
        batch = pairs.read_manifest(extra)
        self.assertGreater(batch.sensitivity[0], 0.0)
        ckpt = self.path / "pairs.pt"
        with redirect_stdout(io.StringIO()):
            tr.main(
                [
                    "--manifest",
                    str(data),
                    "--pairs",
                    str(extra),
                    "--output",
                    str(ckpt),
                    "--epochs",
                    "2",
                ]
            )
        self.assertTrue(ckpt.is_file())
        new = tr.predict(ckpt, [(self.path / "spec-3.fits", 0.04)])
        self.assertTrue(np.isfinite(new["median"][0]))


if __name__ == "__main__":
    unittest.main()
