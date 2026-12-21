"""Aperture stellar velocity dispersions from broad-line AGN spectra."""

from ._templates import prepare
from .api import example_file, measure, measure_many, model_info, profile, self_test

__version__ = "0.2.0"
__all__ = [
    "example_file",
    "measure",
    "measure_many",
    "model_info",
    "prepare",
    "profile",
    "self_test",
]
