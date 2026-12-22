# Measuring a stellar velocity dispersion

## Before the fit

Use a single **observed-frame SDSS spectrum** and the systemic redshift of the galaxy. The stellar absorption lines need to fall close to the expected wavelengths. If an AGN has a substantial line shift, check the redshift against stellar or narrow emission lines.

The `COADD` binary table must have the following columns. Column names are case-insensitive.

| Column | Meaning |
| --- | --- |
| `loglam` | Base-10 logarithm of observed vacuum wavelength in Å, increasing at constant spacing |
| `flux` | Flux density in the original SDSS units |
| `ivar` | Inverse variance in the same flux units |
| `wdisp` | Gaussian width of the instrumental profile in pixels |
| `and_mask` | SDSS pixel flags. A nonzero value excludes the pixel |

Keep the original sampling. In particular, shifting a rebinned spectrum to the rest frame before calling the program would apply the redshift twice. Data from a different instrument require a separate resolution model and validation.

The software accepts redshifts from 0.01 to 0.90 by default. Most measurements used for the black hole mass relation come from nearby galaxies. At higher redshift, the available absorption features and signal-to-noise ratios differ. The numerical input range alone gives no guarantee of accuracy.

## Which error should I use?

For the nearby AGNs in the paper, use `sx_cal` in dex. The code first integrates the log dispersion over the internal quantiles. It then compares the prediction with eight views of each of 398 MaNGA galaxies. The 64 closest **distinct galaxies** contribute a weighted 68th percentile of absolute log errors, accounting for uncertainty in the reference dispersion. The matching coordinates include the width and shape of the prediction, agreement among estimators, instrumental resolution and stellar absorption strength.

Keck and Magellan measurements of 89 AGNs set the final scale. The fitted width depends on the internal width, local error and continuum S/N. The direct coefficients on resolution and line strength are zero in the fitted scale model. Both still enter the neighbor search. Neither the black hole mass nor a pPXF measurement enters this calculation.

A one-sigma interval in log space corresponds to multiplying and dividing the point estimate by `10**sx_cal`. The fractional error for selection is `ln(10) * sx_cal`. The internal percentiles and the earlier transfer calibration serve as diagnostics. No additional error floor or factor of 1.43 should be applied to `sx_cal`.

Of 41 objects in the main sample with higher resolution data, 28 agree within the combined one-sigma error. For those below 80 km/s in reference dispersion, the corresponding count is 6 of 12. Check the calibration on independent spectra when working near the instrumental resolution or outside the nearby sample.

## Quality cuts

The code uses the native SDSS pixels to measure Ca K, Fe5270, Fe5335 and the three Ca II triplet lines. A detection requires a local continuum S/N of at least 10 per pixel and an equivalent width at least three times its uncertainty. The uncertainty includes the continuum fit. A 3σ detection of Paschen-14 in emission or absorption, or O I 8446 in emission, removes all three triplet lines from the count. The optical lines remain eligible.

A spectrum passes `strict20` if it is measured, at least two features qualify, the SDSS `PLATEQUALITY` value is good or marginal and the fractional error is at most 20%. Keep the original metadata table. A missing or unrecognized plate flag yields `unknown_plate`. The code still returns a measurement when possible. A dispersion below the instrumental width is flagged and remains eligible. The application also requires redshift and catalog cuts, described in the [reproduction guide](reproduce.md).

## Read the result

`dv.measure` returns a dictionary. Velocities and dispersions are in km/s. To avoid assigning a dispersion to an unconstrained spectrum, first examine the status, wavelength coverage and absorption features.

| Field | Interpretation |
| --- | --- |
| `status` | `measured` if the spectrum passes the wavelength checks and at least one fit window contributes. `unsupported` when the necessary pixels are missing. `extrapolation` flags a successful calculation outside the redshift range when explicitly allowed. |
| `sigma_star` | Median of the final predicted distribution, identical to `median`. This is the adopted point estimate. |
| `sx_cal`, `fractional_error` | Calibrated log width (dex) and linearized fractional error. A value of 0.20 in the latter means 20%. |
| `sigma_lower`, `sigma_upper` | Calibrated lower and upper bounds (km/s). |
| `error_kms_linearized` | Product of the dispersion and fractional error in km/s. |
| `raw_dex`, `risk_dex` | Internal log width and local error (dex). |
| `inst_sigma_kms`, `below_inst` | Native instrumental width and a flag for dispersions below this width. |
| `grid_lsf`, `grid_abs` | Resolution (km/s) and absorption diagnostic on the projected grid used to match reference galaxies. |
| `clean_n`, `clean_lines`, `cat_veto` | Qualifying feature count, line names and triplet exclusion flag. |
| `snr`, `platequality` | Median continuum S/N over usable features (optical fallback) and SDSS plate flag. |
| `strict20`, `quality_reason` | Spectral quality and reason for rejection. Unsupported and extrapolated cases have no calibrated error. |
| `within_application_redshift` | True for 0.010 ≤ z ≤ 0.055. Checked separately from spectral quality. |
| `q16`, `q84` | Bounds of the central 68% internal interval. Use `q05` and `q95` for 90%. The distribution can be asymmetric. |
| `sd` | Standard deviation of the internal distribution. |
| `transfer_q16`, `transfer_q84` | Bounds after a separate empirical calibration on 398 galaxies with SDSS and MaNGA spectra. This calibration leaves the median fixed. Its coverage depends on the population. |
| `prior_span` | Difference between medians after reweighting the inferred distribution toward high and low dispersions. A large change indicates prior sensitivity. |
| `nwin`, `nwin_max` | Minimum and maximum numbers of usable windows among the base networks. The count measures coverage. A weak absorption line can have full coverage. |
| `velocity` | Estimated stellar velocity offset with respect to the supplied redshift, used to allow for shifts of the absorption lines. |

For a comparison with a separate measurement of known uncertainty, specify that uncertainty once. For example, `dv.measure(path, z, reference_error=10.)` convolves the transfer distribution with a Gaussian of width 10 km/s. The returned `comparison_q16` and `comparison_q84` already include this contribution. Do not add it again. Leave this argument out when measuring a new object.

To save the distributions, pass `quantiles=True`. The probability levels in `probability` correspond to the dispersions in `quantiles` and `transfer_quantiles`. Central intervals summarize the model's uncertainty under its training population. Check their coverage with repeat or external measurements appropriate to your data.

## Inspect the pixels

![Synthetic spectrum and the two cumulative distributions](figures/measurement.png)

The [example notebook](../notebooks/measure_sdss.ipynb) uses a synthetic spectrum with broad Hα and Hβ. The blue segments in the top panel show the pixels entering the fit for `F_extra`. In the bottom panel the dashed line marks the inferred dispersion. The dots mark the 16th and 84th percentiles. The shading shows the calibrated interval used in this work. Calibrating the width against nearby galaxies changes these percentiles while keeping the median fixed.

```python
import dl_veldisp as dv

pixels = dv.profile(dv.example_file(), 0.08, branch="F_extra")
keep = pixels["used"]
print(keep.sum(), "pixels in", pixels["nwin"], "windows")
print(pixels["wave"][keep][:5])
```

`wave` is the vacuum rest wavelength in Å. `valid` records valid projected pixels. `used` applies the selected branch's wavelength cuts and coverage requirement. `weight_fraction` is the fraction of projected inverse variance retained after weighting and clipping. A zero weight removes a pixel from the fit.

The `F_extra` branch uses fixed cuts. The `F_spectra` and `F_precise` branches also downweight weak nuclear emission. The networks use parts of 3660–4825, 5042–5800, 7370–8410 and 8470–8810 Å. Strong lines and the region from 5900 to 7250 Å are excluded. At Ca K and the G band the minimum instrumental width is 82 km/s.

At low signal-to-noise ratio or small host fraction, a prediction can move toward the middle of the training distribution. For a catalog analysis, test recovery at both ends of the dispersion range. A small scatter between repeated measurements alone cannot rule out this bias. Disk light and unresolved rotation can also broaden the integrated absorption profile. Measuring a bulge dispersion requires additional information about the aperture and galaxy structure.

## Offline use and checks

* `DL_VELDISP_CACHE` sets the parent directory for the local template cache. The default is `~/.cache/dl_veldisp`.
* `DL_VELDISP_EMILES` points to a local `spectra_emiles_9.0.npz` file. The code verifies its SHA-256 digest before use.
* `DL_VELDISP_OFFLINE=1` disables template downloads. You can also call `dv.prepare(download=False)` to check the local installation.
* `python -m dl_veldisp check` verifies model files and reproduces the [example measurement](../dl_veldisp/examples/expected.json). The [example generator](../examples/make_sdss_example.py) uses analytic continua, absorption and emission lines, and noise.

Batch input errors such as a missing column or invalid redshift stop the run. Correct the input and rerun the command. A spectrum with inadequate coverage produces a row with status `unsupported` and no point estimate.
