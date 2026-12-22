# Stellar velocity dispersions of AGN host galaxies

DL_veldisp measures the stellar velocity dispersion within the SDSS fiber from a broad-line AGN spectrum and a systemic redshift. Sixteen neural networks combine information from stellar template fits across the spectrum. The result is an aperture measurement. Disk stars and unresolved rotation can contribute to the line width.

[Version 0.3.0](https://github.com/MaxSun-PKU/DL_veldisp/releases/tag/v0.3.0) retains the v22.2 dispersion estimates. It adds the uncertainty for each spectrum, the quality criteria used by Sun et al. and the data needed to repeat the mass–dispersion fits.

## Install

Use Python 3.10 or 3.11 in a new environment. This command installs the pretrained weights, calibration data and dependencies.

~~~bash
python -m pip install https://github.com/MaxSun-PKU/DL_veldisp/releases/download/v0.3.0/dl_veldisp-0.3.0-py3-none-any.whl
python -m dl_veldisp prepare
python -m dl_veldisp check
~~~

The first preparation downloads the [E-MILES library](https://github.com/micappe/ppxf_data) and builds the stellar templates. Subsequent measurements run locally on a CPU. For offline use, supply the [template file](https://raw.githubusercontent.com/micappe/ppxf_data/ee81d141a350a852833948a68af9ca194cde2e8e/spectra_emiles_9.0.npz) with `python -m dl_veldisp prepare --emiles spectra_emiles_9.0.npz`.

The synthetic test spectrum yields about **165.6 km/s** with an uncertainty of **0.075 dex**. The example has no SDSS plate metadata, so it deliberately fails the paper's quality cut.

## Measure one spectrum

Pass the original observed-frame SDSS FITS file and the systemic redshift. Keep the COADD wavelength grid, inverse variance, instrumental width and mask flags intact.

~~~python
import dl_veldisp as dv

result = dv.measure(dv.example_file(), z=0.08)  # replace both arguments for your target
if "sx_cal" in result:
    print("Stellar dispersion (km/s)", result["sigma_star"])
    print("Uncertainty in log10 dispersion (dex)", result["sx_cal"])
    print("Lower and upper bounds (km/s)", result["sigma_lower"], result["sigma_upper"])
    print("Passes spectral cuts", result["strict20"])
print(result["status"], result["quality_reason"])
~~~

Use **sx_cal** directly as the uncertainty in log dispersion. It already includes the external calibration from 89 AGNs with Keck or Magellan measurements. The corresponding fractional uncertainty is ln(10) × sx_cal. The internal and transfer quantiles are retained for comparison. See [How to read a measurement](docs/measurements.md) for units, quality flags and limits of the calibration.

The nearby AGN analysis requires at least two detected absorption features, a known plate quality of good or marginal, and a fractional error at most 20%. **strict20** tests those conditions. The parent catalog also has redshift and broad Hα requirements. The flag **within_application_redshift** reports whether the redshift lies between 0.010 and 0.055 inclusive. An individual FITS file does not establish catalog eligibility.

## Measure a sample

Create a CSV file with one row per target. File paths are relative to that file. The object name is optional.

~~~csv
object,file,z
AGN-1,spectra/first.fits,0.032
AGN-2,spectra/second.fits,0.048
~~~

~~~bash
python -m dl_veldisp measure spectra/first.fits 0.032
python -m dl_veldisp batch targets.csv --output dispersions.csv
~~~

Choose a new output file. Every spectrum retains its input position and quality flags. Spectra with insufficient coverage have status `unsupported` and no dispersion.

## Reproduce the paper

The following command works offline without template preparation.

~~~bash
python -m dl_veldisp paper
~~~

It recalculates the errors from the spectral diagnostics for 463 AGNs, checks membership object by object, and fits each relation by orthogonal distance regression. The input masses use broad Hα and the [Greene & Ho (2005)](https://doi.org/10.1086/431897) estimator. The fits use individual measurements. The intercept is the predicted log₁₀ black hole mass in solar units at 100 km/s.

| Sample | AGNs | Network slope | pPXF slope |
| --- | ---: | ---: | ---: |
| Main sample | 376 | 2.89 | — |
| Common sample before the two cuts | 437 | 3.32 | 2.98 |
| After the absorption requirement | 393 | 3.04 | 2.75 |
| After the quality cuts | 373 | 2.92 | 2.67 |

The main fit has an intercept of 6.42. Three of the 376 spectra lack an acceptable pPXF fit. Both methods use the same objects and masses in each paired comparison.

~~~python
import dl_veldisp as dv

table = dv.paper_sample()
main = table[table["selected"]]
paired = table[table["common"]]
print(len(main), len(paired))
print(dv.paper_fits()[0])
~~~

[Download the paper data and analysis](https://github.com/MaxSun-PKU/DL_veldisp/releases/download/v0.3.0/DL_veldisp-paper.zip) for the calibration, observing-plate bootstrap, figures, tables and checks against the original spectra. The [reproduction guide](docs/reproduce.md) describes the starting point and requirements for each calculation.

## Notebooks and training

[Download the source](https://github.com/MaxSun-PKU/DL_veldisp/archive/refs/tags/v0.3.0.zip), unpack it and run these commands from the directory containing pyproject.toml.

~~~bash
python -m pip install -e ".[notebooks]"
python -m jupyterlab
~~~

* [Measure a spectrum and fit the mass–dispersion relation](notebooks/measure_sdss.ipynb) shows the pixels used by the network, the calibrated interval and each sample cut.
* [Train one network](notebooks/train_dispersion.ipynb) uses validation spectra to select a training epoch and evaluates the saved network on test spectra.
* [Training on your own spectra](docs/train.md) covers labels, groups, pixel weights and paired line widths. A new network needs its own calibration.
* The [earlier reconstruction model](docs/reconstruction.md) produces separate host and AGN spectra.

## Citation and data credits

Please cite Sun, Jiang, Bosman & Cheng and report the software tag and the output of `dv.model_info()`. See [CITATION.cff](CITATION.cff) and the [data and software credits](THIRD_PARTY_NOTICES.md). Credit [Vazdekis et al. (2016)](https://doi.org/10.1093/mnras/stw2231) for E-MILES and [Cappellari (2017)](https://doi.org/10.1093/mnras/stw3020) for pPXF where applicable.

The source code is distributed under the [GNU General Public License v3.0](LICENSE). Please include your version and a minimal example when reporting an [issue](https://github.com/MaxSun-PKU/DL_veldisp/issues).
