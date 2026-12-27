"""Stability-Filtered Adaptive Lasso (SFAL): reliable feature selection under multicollinearity."""
from .estimators import (OLS, SFAL, AdaptiveLasso, ElasticNetCV, Lasso1SE, LassoBIC,
                         LassoCV, StabilitySelection, fit_all_methods)

__all__ = ["SFAL", "AdaptiveLasso", "StabilitySelection", "LassoCV", "Lasso1SE",
           "LassoBIC", "ElasticNetCV", "OLS", "fit_all_methods"]
__version__ = "1.0.0"
