# Reproducing the measurements and fits

## From measured spectral features

The wheel includes [the 463 spectra used for the selection tests](../dl_veldisp/examples/selection.csv) as a table of measurements. No spectrum is downloaded for this calculation. Run `python -m dl_veldisp paper` to recompute the local errors from 398 reference galaxies, apply the external calibration, check the membership flags and fit the slopes.

The table starts after the parent catalog requirements in Section 2.3. It stores a spectrum ID, redshift, measured absorption count, plate quality, network diagnostics, pPXF results and broad Hα mass for each object. The inputs include the dispersion in km/s (`sigma`) and its internal log width (`raw_dex`). The latter uses the full quantile curve. Calibrated uncertainties for the network (`sx_cal`) and pPXF (`pp_sx`) are in dex. The column `GH05_dlogM` already includes 0.35 dex of scatter in quadrature. Use the supplied errors once.

| Flag | Count | Definition |
| --- | ---: | --- |
| expanded | 397 | Two or more detected features |
| selected | 376 | Absorption, plate quality and ≤20% fractional uncertainty |
| before_abs | 437 | Acceptable pPXF fit, excluding four objects shared with the calibration set |
| after_abs | 393 | The preceding 437 with the absorption requirement |
| common | 373 | The preceding 393 with the network error and plate requirements |

A single cut on the network error is applied to both methods in the paired fits. The three objects with rejected pPXF fits remain in the primary network fit. No lower threshold is placed on the measured dispersion.

The fit minimizes the sum of squared residuals in log mass divided by the variance along that direction, `sy**2 + slope**2 * sx**2`. The code solves for the intercept at each trial slope. This is the linear ODR objective for independent errors in the two coordinates. The data points are unbinned. The full analysis checks these fits against ODRPACK.

## From the calibration samples

Download [DL_veldisp-paper.zip](https://github.com/MaxSun-PKU/DL_veldisp/releases/download/v0.3.0/DL_veldisp-paper.zip). Extract it and enter the directory containing `reproduce.py`. Install the v0.3.0 wheel as described in the [README](../README.md#install). For the original numerical environment, use Python 3.10 and the archive's pinned dependencies.

~~~bash
python -m pip install -r requirements.txt
python -m dl_veldisp prepare
python -B reproduce.py --out ../results
~~~

The default run uses stored measurements to reproduce the paper tables and figures. The intervals in this run use the archived bootstrap draws. To repeat the calibration and all 10,000 joint plate draws, run the following command with a new output directory.

~~~bash
python -B reproduce.py --bootstrap --out ../full
~~~

Read `uncertainty/output/fits.csv` and `uncertainty/output/paired.csv` in the archive for the reference fits and paired contrasts. The primary analysis holds membership fixed and repeats both error calibrations. For 376 objects the slope is 2.89 (95% interval 2.25–3.57). For the same 373 spectra the difference in slopes, network minus pPXF, is +0.26 (−0.11 to +0.65). Subtraction uses the unrounded fits.

## From SDSS spectra

Follow the archive README for the Liu et al. tables, the original FITS files and the optional pPXF and broad Hβ refits. The survey files and the external template libraries are separate downloads. After preparing the environment, run these commands inside the extracted archive to check the network from SDSS inputs.

~~~bash
python -B code/fetch_spectra.py ../nearby
python -B code/remeasure_indices.py ../nearby
python -B uncertainty/check_spectra.py ../nearby
~~~

The redshift belongs to each measurement. Use the values in the supplied tables. Alternative redshifts can change the inferred line widths. Floating-point differences across numerical libraries can affect individual template fits. Use the pinned versions for numerical comparisons.

The [training example](../notebooks/train_dispersion.ipynb) trains one member. The paper analysis uses frozen weights and reference measurements. It does not regenerate the full training set or retrain the ensemble.

## Installation checks

The wheel uses an analytic synthetic example (165.6 km/s, 0.075 dex). The separate paper archive uses a different mock spectrum to test the original analysis program (112.1 km/s, 0.150 dex). Always compare the same FITS file and redshift between the two interfaces. The archive labels the calibrated width `full_dex`. It corresponds to `sx_cal` in the wheel.
