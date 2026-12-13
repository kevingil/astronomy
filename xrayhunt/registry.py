"""Catalog registry: one place that says where each archive table lives and
which columns mean RA/Dec/positional-error/flux. Agents should add catalogs
here rather than hard-coding table names in strategies."""
from dataclasses import dataclass, field

HEASARC_TAP = "https://heasarc.gsfc.nasa.gov/xamin/vo/tap"
VIZIER_TAP = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap"
SIMBAD_TAP = "https://simbad.cds.unistra.fr/simbad/sim-tap"
GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap"


@dataclass
class Catalog:
    key: str
    service: str
    table: str
    ra: str
    dec: str
    name: str = "name"
    poserr: str | None = None       # 1-sigma positional error column (arcsec) if any
    poserr_default: float = 2.0     # arcsec used when poserr is None/NULL
    extra: list[str] = field(default_factory=list)
    band: str = "x-ray"
    note: str = ""


CATALOGS: dict[str, Catalog] = {c.key: c for c in [
    # --- X-ray ---
    Catalog("4xmm", HEASARC_TAP, "xmmssc", "ra", "dec", "name", "error_radius", 2.0,
            ["flux", "hr2", "hr3", "variability_flag"], note="4XMM serendipitous source catalog (latest DR on HEASARC)"),
    Catalog("csc", HEASARC_TAP, "csc", "ra", "dec", "name", "error_ellipse_r0", 1.0,
            ["flux_aper_b", "hard_hm", "var_flag"], note="Chandra Source Catalog (HEASARC mirror)"),
    Catalog("2sxps", HEASARC_TAP, "swift2sxps", "ra", "dec", "name", "err90", 5.0,
            ["rate_band0", "hr1", "hr2"], note="Swift-XRT 2SXPS point sources"),
    Catalog("erass1", VIZIER_TAP, '"J/A+A/682/A34/erass1-m"', "RA_ICRS", "DE_ICRS", "IAUName", "RADEC_ERR", 5.0,
            ["ML_FLUX_1", "DET_LIKE_0", "EXT_LIKE"], note="eROSITA-DE DR1 main catalogue (western Galactic hemisphere only)"),
    Catalog("2rxs", HEASARC_TAP, "rass2rxs", "ra", "dec", "name", None, 15.0, ["count_rate"], note="ROSAT 2RXS"),
    # --- gamma ---
    Catalog("4fgl", HEASARC_TAP, "fermilpsc", "ra", "dec", "name", None, 0.0,
            ["semi_major_axis_95", "semi_minor_axis_95", "position_angle_95", "assoc_name_1", "class_1",
             "variability_index", "lp_beta", "flux_1000_100000"], band="gamma",
            note="Fermi-LAT 4FGL (latest DR on HEASARC); 95% ellipse in degrees"),
    # --- known-object checks ---
    Catalog("psrcat", VIZIER_TAP, '"B/psr/psr"', "RAJ2000", "DEJ2000", "PSRJ", None, 1.0, ["P0", "DM"],
            band="radio", note="ATNF pulsar catalogue (VizieR mirror)"),
    Catalog("gaia", GAIA_TAP, "gaiadr3.gaia_source", "ra", "dec", "source_id", None, 0.1,
            ["phot_g_mean_mag", "parallax", "parallax_over_error", "bp_rp"], band="optical"),
]}


def get(key: str) -> Catalog:
    if key not in CATALOGS:
        raise KeyError(f"unknown catalog {key!r}; known: {', '.join(CATALOGS)}")
    return CATALOGS[key]
