# Third-party data and software

This repository includes or downloads spectral templates and survey data that
should be cited separately from the `DL_veldisp` source code.

## E-MILES and the profile estimator

The profile estimator builds its stellar templates locally from
[spectra_emiles_9.0.npz](https://github.com/micappe/ppxf_data/tree/ee81d141a350a852833948a68af9ca194cde2e8e).
Please credit [Vazdekis et al. (2016)](https://doi.org/10.1093/mnras/stw2231)
and follow the [provider's guidance](https://github.com/micappe/ppxf_data).
The E-MILES spectra are obtained separately. The analytic FITS file used
in the tutorial is generated from the equations in examples/make_sdss_example.py.

The published model parameters include window weights and basis functions
learned from training spectra. The package contains no observed SDSS spectra.
The following template and FSPS requirements apply to the earlier
reconstruction workflow.

## Fe II templates

- `scripts/park_template.txt` represents the optical Fe II template described
  by Park et al. (2022), doi:10.3847/1538-4365/ac3f3e.
- `reference/feii_templates/fe_uv.txt` and `fe_optical.txt` are distributed by
  [PyQSOFit](https://github.com/legolason/PyQSOFit), which is released under
  GPL-3.0. The UV composite incorporates wavelength regions associated with
  Vestergaard & Wilkes (2001) and Tsuzuki et al. (2006). See the manifest and
  `reference/feii_templates/README.md` for provenance.

Users should cite the underlying template papers in scientific work. Adding a
template to a local run does not transfer ownership or change its original
terms of use.

## SDSS spectra

The SDSS FITS spectra are downloaded from the public SDSS Science Archive
Server and are not stored in this repository. Publications should include the
SDSS acknowledgment and the survey/data-release citations appropriate to the
spectra used.

## FSPS

FSPS and python-FSPS are external dependencies. They are not redistributed in
this repository. Cite Conroy, Gunn, & White (2009), Conroy & Gunn (2010), and
the python-FSPS software release as appropriate.

## Reference measurements

The packaged tables contain derived observables and calibration statistics.
Please credit the [SDSS](https://www.sdss.org/), [MaNGA](https://doi.org/10.3847/1538-3881/ab44a2),
[Liu et al. (2019)](https://doi.org/10.3847/1538-4365/ab298b) for the
AGN catalog, and [Greene & Ho (2005)](https://doi.org/10.1086/431897)
for the Hα mass estimator. The reference dispersions used to calibrate
the errors are from [Xiao et al. (2011)](https://doi.org/10.1088/0004-637X/739/1/28),
[Harris et al. (2012)](https://doi.org/10.1088/0067-0049/201/2/29),
[Hiner et al. (2012)](https://doi.org/10.1088/0004-637X/756/2/162)
and [Sexton et al. (2019)](https://doi.org/10.3847/1538-4357/ab21d5).
See CREDITS.md in the paper archive for all survey acknowledgments and
source-specific terms.
