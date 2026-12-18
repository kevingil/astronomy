"""Core data structures and detector interface for TESS transient hillclimbing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class CutoutCube:
    """Standardized TESS FFI pixel cutout cube.

    Attributes:
        cube_id: Unique identifier (e.g. "NGC4993_S10" or "SN2018fhw_S01").
        time: 1D array of BTJD timestamps (days), shape (T,).
        flux: 3D array of calibrated flux (e-/s), shape (T, H, W).
        flux_err: 3D array of flux uncertainties (e-/s), shape (T, H, W).
        quality: 1D integer array of TESS SPOC quality bitmasks, shape (T,).
        target_xy: (x, y) 0-indexed pixel coordinate of target galaxy in cutout.
        ra: Target right ascension in degrees.
        dec: Target declination in degrees.
        sector: TESS sector number.
        camera: TESS camera (1-4).
        ccd: TESS CCD (1-4).
        cadence_sec: Exposure cadence in seconds (1800, 600, or 200).
        zp_tess: Photometric zero point in TESS mag (default ~20.44 e-/s).
        meta: Optional dictionary with host properties (dist_mpc, L_K, etc.).
        ref_flux: Optional 2D reference image from an alternate quiet TESS sector.
    """

    cube_id: str
    time: Any  # np.ndarray float64 (T,)
    flux: Any  # np.ndarray float32 (T, H, W)
    flux_err: Any  # np.ndarray float32 (T, H, W)
    quality: Any  # np.ndarray int32 (T,)
    target_xy: tuple[float, float]
    ra: float
    dec: float
    sector: int
    camera: int = 0
    ccd: int = 0
    cadence_sec: float = 1800.0
    zp_tess: float = 20.44
    meta: dict[str, Any] = field(default_factory=dict)
    ref_flux: Any = None  # Optional np.ndarray float32 (H, W)


@dataclass
class CandidateEvent:
    """A candidate transient brightening detected in a CutoutCube."""

    cube_id: str
    score: float  # Calibrated detection statistic (higher = stronger positive burst)
    t_peak: float  # BTJD of peak brightening
    t_start: float  # Estimated rise start BTJD
    duration_days: float  # Estimated FWHM / active duration in days
    peak_flux_eps: float  # Estimated peak ePSF/aperture flux (e-/s)
    peak_mag: float  # Estimated apparent TESS magnitude at peak
    track: str  # "kn_fast" | "sn_slow" | "anomaly" | "combined"
    centroid_dx: float = 0.0  # Sub-pixel offset in x from target_xy (pixels)
    centroid_dy: float = 0.0  # Sub-pixel offset in y from target_xy (pixels)
    stationary_llr: float = 0.0  # Log-likelihood ratio: stationary vs moving PSF
    diagnostics: dict[str, Any] = field(default_factory=dict)


class Detector(Protocol):
    """Standard interface implemented by every hillclimbing detector."""

    name: str
    version: str

    def detect(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
        """Search a CutoutCube for transient brightenings.

        Args:
            cube: Input CutoutCube (pixel time series).
            sign: +1 for normal positive brightenings; -1 for inverted-flux null
                control (detector MUST treat negative excursions as target signal
                identically to positive excursions when sign == -1).
        Returns:
            List of CandidateEvent sorted by descending score.
        """
        ...
