# Train a dispersion network

Start with the [training notebook](../notebooks/train_dispersion.ipynb) or run the following commands after [installation](../README.md#install).

```bash
python -m dl_veldisp check
python -m dl_veldisp.training --demo --epochs 24 --output example_member.pt
```

The demo uses the same stellar library for the mock galaxies and the estimator. It illustrates the calculation and usually finishes quickly on a CPU. It cannot test whether the model generalizes to a survey.

## Supply labeled spectra

Prepare a CSV with one spectrum per row. File paths are relative to the CSV. The following rows illustrate the format. A training set should contain many more objects, spanning the dispersion range, host fractions and wavelength coverage of interest.

```csv
file,z,sigma_star,group,split,velocity
mocks/001a.fits,0.04,115,001,train,12
mocks/001b.fits,0.04,115,001,train,12
mocks/002.fits,0.11,184,002,val,-15
mocks/003.fits,0.05,210,003,test,7
```

* `file` and `z` identify an [SDSS-format spectrum](measurements.md) and its systemic redshift.
* `sigma_star` is the input stellar dispersion in km/s, between 30 and 700. For observed spectra, use independent reference measurements and check their uncertainties. A model trained to match another estimator can inherit its systematic errors.
* `group` identifies a parent galaxy or a group of related mocks. Keep repeated observations together. When different galaxies share an observing plate or empirical nuclear template, assign connected groups to the same split before training.
* `split` can be `train`, `val` or `test`. The loader rejects groups spanning multiple splits. Without this column it reserves 20% of the groups for validation using the supplied seed. Keep a separate test sample for that case.
* `velocity` is the stellar velocity relative to the input redshift in km/s. Positive values correspond to longer wavelengths. Omit the column if these labels are unavailable.

Every wavelength window needs at least one usable spectrum in the training set so that its normalization can be estimated. Individual objects may have incomplete coverage. Include low-redshift spectra if the red windows are missing. The code checks coverage and labels before fitting.

```bash
python -m dl_veldisp.training --manifest training.csv --epochs 24 \
    --batch-size 128 --seed 42 --output member.pt
```

By default, `F_extra` uses fixed wavelength cuts. The other two branches reduce the weight of pixels likely to contain emission. Add `--branch F_spectra` or `--branch F_precise` to the training command to use the corresponding pretrained pixel weights. The latter applies stronger downweighting. If you compare these models, keep the sample split and seed fixed and save each run in a new file.

The saved file contains the network weights, pixel weighting scheme, feature means and scales, training history and selected epoch. Keep it with your input manifest. The program refuses to overwrite an existing checkpoint. To use it in a new Python session, run

```python
from dl_veldisp import training

pred = training.predict("member.pt", [("target.fits", 0.076)])
print(pred["median"][0], pred["q16"][0], pred["q84"][0])
```

These intervals belong to the new network. Evaluate their coverage before quoting errors on real spectra. The empirical calibration supplied for the full ensemble does not carry over.

## Optional matched pairs

The paper also uses pairs of mock spectra to constrain the change in dispersion. Each pair shares the stellar population, nuclear spectrum, instrumental profile, redshift and **noise realization**. Only the stellar broadening changes. Two independent visits of one AGN do not meet this condition.

For a short example, run the last section of the [notebook](../notebooks/train_dispersion.ipynb). For your own pairs, make a separate CSV. Each row lists the member with the lower dispersion first. The `group` must be absent from the validation and test sets. Use the same velocity convention as in the main CSV and include the `velocity` column in both files or neither.

```csv
file_lo,file_hi,sigma_lo,sigma_hi,z,group,host_fraction,target_snr,velocity
pairs/04a.fits,pairs/04b.fits,80,260,0.04,004,0.20,35,8
```

`host_fraction` is the fraction of continuum light from the galaxy at 5100 Å. `target_snr` is the S/N per pixel adopted when setting the noise level. These two labels set training weights. They never enter a dispersion estimate. Each pair must have the same pixel mask, inverse variance and instrumental resolution. Use an even batch size.

```bash
python -m dl_veldisp.training --manifest training.csv --pairs pairs.csv \
    --epochs 24 --batch-size 128 --output paired_member.pt
```

The additional terms compare the change in the estimated dispersion with the input change. They use the coefficients of the two `F_extra_paired` networks. The weight falls when the continuum-subtracted stellar profiles are difficult to distinguish at the input noise level. See [pairs.py](../dl_veldisp/pairs.py) for the sensitivity calculation and weights.

## What the network learns

The [feature extractor](../dl_veldisp/_engine/lensencode.py) compares stellar templates with the spectrum over 16 dispersions and 11 velocity offsets. Each of 12 wavelength windows supplies 63 quantities describing the spectrum and the template fits, as well as a coverage flag. A shared network encodes each window. A second branch uses 52 summaries and two grids of fit quality across all the windows. The joint layers predict a mixture of six distributions for dispersion and velocity. Three components describe shifts from the template solutions. The other three have free centers.

Training minimizes $-\ln p(\sigma_\star)-0.22\ln p(v\mid\sigma_\star)$. Without velocity labels the second term is omitted. The default tutorial uses one network with fixed masks (`F_extra`), AdamW, a constant learning rate of 0.001 and the epoch with the lowest validation loss. Only the training spectra set the feature normalization. The optional pair loss applies during training.

## How the published ensemble differs

The paper uses 16 separately trained dispersion networks. The published run used a peak learning rate of 0.0017 with cosine decay and weight decay of 0.012. The validation score included dispersion errors, predicted distributions and the response to changes in line broadening. The following tables record the settings and results.

| File | Contents |
| --- | --- |
| [checkpoints.csv](training/checkpoints.csv) | Network name, random seed, sample sizes, loss coefficients, selected epoch and checkpoint digest |
| [training.csv](training/training.csv) | Loss, learning rate and validation scores by epoch. Columns starting with `h20`, `h40` and `h70` refer to host fractions of 0.20, 0.40 and 0.70. |
| [blend_base_point.csv](training/blend_base_point.csv) | Relative contributions of six networks to the first estimate. A seventh sets the balance between the narrow and broad cases. |
| [blend_point.csv](training/blend_point.csv) | Weights of the initial estimate, refinements and remaining nine networks. The names `sharp` and `wide` refer to the width of the initial distribution. |

The full program evaluates the saved networks, fits a common mixture of 20 stellar populations and applies three small networks trained to correct the initial estimate. It combines the predicted quantiles using weights fixed on validation spectra. For the published estimator, call `dl_veldisp.measure`. The custom-training commands fit a new member on the supplied data. They do not regenerate the survey training sample, the full ensemble or the transfer calibration.

Before using a new network for a scientific measurement, check the median bias and interval coverage as functions of input dispersion, S/N and host fraction. Use unseen stellar populations, galaxy spectra or instruments where possible. A small scatter can accompany a weak response to changes in line width.
