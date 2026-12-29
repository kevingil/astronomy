"""Backward-compatible alias for canonical AstroCubeST v0.9.0 (`snkn.models.astro_cube_st`)."""
from .astro_cube_st import (
    AstroCubeSTV09 as AstroCubeV09,
    AstroCubeSTV09Config as AstroCubeV09Config,
    AstroCubeSTV09Encoder as AstroCubeV09Encoder,
    AstroCubeSTV09Output as AstroCubeV09Output,
    MultiStreamPixelStem,
    count_astrocube_st_parameters as count_astrocube_parameters,
    vicreg_covariance_loss,
)

__all__ = [
    "AstroCubeV09",
    "AstroCubeV09Config",
    "AstroCubeV09Encoder",
    "AstroCubeV09Output",
    "MultiStreamPixelStem",
    "count_astrocube_parameters",
    "vicreg_covariance_loss",
]
