"""Aperture stellar velocity dispersions from broad-line AGN spectra."""

from ._templates import prepare
from .api import example_file, measure, measure_many, model_info, profile, self_test
from .paper import paper_fits, paper_sample

__version__ = "0.3.0"
__all__ = [
    "example_file",
    "measure",
    "measure_many",
    "model_info",
    "paper_fits",
    "paper_sample",
    "prepare",
    "profile",
    "self_test",
]
