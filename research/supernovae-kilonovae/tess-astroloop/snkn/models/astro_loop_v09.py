"""Backward-compatible alias for canonical AstroCubeST v0.9.0 (`snkn.models.astro_cube_st`)."""
from .astro_cube_st import (
    AstroCubeSTV09 as AstroLoopV09,
    AstroCubeSTV09Config as AstroLoopV09Config,
    AstroCubeSTV09Encoder as AstroLoopV09Encoder,
    AstroCubeSTV09Output as AstroLoopV09Output,
    MultiStreamPixelStem,
    count_astrocube_st_parameters as count_v09_parameters,
    vicreg_covariance_loss,
)

__all__ = [
    "AstroLoopV09",
    "AstroLoopV09Config",
    "AstroLoopV09Encoder",
    "AstroLoopV09Output",
    "MultiStreamPixelStem",
    "count_v09_parameters",
    "vicreg_covariance_loss",
]
