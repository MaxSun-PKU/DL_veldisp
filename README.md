# Stellar velocity dispersions of AGN host galaxies

DL_veldisp estimates the stellar velocity dispersion within the SDSS fiber from a broad-line AGN spectrum and a systemic redshift. A bright nucleus can dilute the host absorption lines. The code measures how well stellar templates fit at different velocities and dispersions. Sixteen neural networks trained on mock spectra use these fits to estimate $\sigma_\star$ and its uncertainty.

The [v0.2.0 release](https://github.com/MaxSun-PKU/DL_veldisp/releases/tag/v0.2.0) includes the **v22.2** weights, a synthetic FITS spectrum and a command-line program. Measurements run on a CPU. The earlier [reconstruction model](docs/reconstruction.md) remains available for work that requires separate host and AGN spectra.

## Install

Use a clean Python 3.10 or 3.11 environment. Download the [wheel](https://github.com/MaxSun-PKU/DL_veldisp/releases/download/v0.2.0/dl_veldisp-0.2.0-py3-none-any.whl) and run these commands in the download directory.

```bash
python -m pip install dl_veldisp-0.2.0-py3-none-any.whl
python -m dl_veldisp prepare
python -m dl_veldisp check
```

The installer includes the pretrained weights and installs PyTorch and the other dependencies. `prepare` downloads [E-MILES](https://github.com/micappe/ppxf_data) once and builds the stellar templates. `check` measures the example and compares the result with the reference calculation. For the supplied spectrum at $z=0.08$, the result is about **165.6 km/s**. This is an installation check. The example uses an analytic model with a stellar line width of 150 km/s.

For offline installation, copy the dependencies, the wheel and [spectra_emiles_9.0.npz](https://github.com/micappe/ppxf_data/raw/ee81d141a350a852833948a68af9ca194cde2e8e/spectra_emiles_9.0.npz) to that machine. After installing the wheel and its dependencies, run `python -m dl_veldisp prepare --emiles spectra_emiles_9.0.npz`. Once the tables are ready, inference requires no network access. Spectra stay on your computer.

## Measure one object

```python
import dl_veldisp as dv

spectrum = dv.example_file()  # replace with an SDSS spec FITS file
result = dv.measure(spectrum, z=0.08)
if result["status"] == "measured":
    print("Stellar dispersion (km/s)", result["sigma_star"])
    print("Internal 68% interval", result["q16"], result["q84"])
else:
    print(result["status"])
```

Use the observed-frame `COADD` extension and the galaxy redshift. Keep the SDSS wavelength grid, inverse variance, resolution and pixel flags. For a local file named `spectrum.fits`, the equivalent command is

```bash
python -m dl_veldisp measure spectrum.fits 0.08
```

Read the [measurement guide](docs/measurements.md) for the file format, masks, interval definitions and limitations at low host fractions. Inspect the absorption lines before interpreting the result. Disk stars and unresolved rotation can contribute to the measured width.

## Measure a sample

Create `targets.csv` with one spectrum per row. File paths are relative to the CSV. The optional `object` column is copied to the output.

```csv
object,file,z
AGN-1,spectra/first.fits,0.072
AGN-2,spectra/second.fits,0.115
```

```bash
python -m dl_veldisp batch targets.csv --output dispersions.csv
```

Choose a new output file. The program keeps the input order. It flags spectra with insufficient wavelength coverage as `unsupported` and leaves the dispersion blank.

## Work with the source

[Download the versioned source](https://github.com/MaxSun-PKU/DL_veldisp/archive/refs/tags/v0.2.0.zip), unpack it and run the following commands in the directory containing `pyproject.toml`.

```bash
python -m pip install -e ".[notebooks]"
python -m dl_veldisp check
python -m jupyterlab
```

* [Measure an SDSS spectrum](notebooks/measure_sdss.ipynb) shows the pixels entering a fit and compares two estimates of uncertainty.
* [Train a dispersion network](notebooks/train_dispersion.ipynb) fits one member, selects the training epoch on validation spectra and evaluates the saved model on a test set.
* [Train on your own spectra](docs/train.md) describes the labels, group assignments, pixel weights and optional training on pairs with known changes in line width.

For a quick training run with synthetic spectra, use `python -m dl_veldisp.training --demo --output member.pt`. This command trains a separate network and leaves the published weights unchanged.

## Citation and data credits

Please cite Sun, Jiang, Bosman & Cheng and record both the software tag and the model version returned by `dv.model_info()`. Use [CITATION.cff](CITATION.cff) for the software authors. Credit [Vazdekis et al. (2016)](https://doi.org/10.1093/mnras/stw2231) for E-MILES and [Cappellari (2017)](https://doi.org/10.1093/mnras/stw3020) for pPXF when applicable. Follow the acknowledgment guidance of the survey supplying your data.

The source is distributed under the [GNU General Public License v3.0](LICENSE). [Third-party credits](THIRD_PARTY_NOTICES.md) cover the template libraries and survey data. Please include your software version and a minimal example when reporting an [issue](https://github.com/MaxSun-PKU/DL_veldisp/issues).
