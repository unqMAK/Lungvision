"""
COVID-19 CT Severity Prediction Package

This package provides a modular pipeline for processing CT scans,
extracting features, and predicting COVID-19 severity using
ensemble machine learning models.
"""

from .main_pipeline import run_pipeline, predict_severity
from .utils.logger_setup import setup_logger

__version__ = "1.0.0" 