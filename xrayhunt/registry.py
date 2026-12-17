"""Catalog registry: one place that says where each archive table lives and
which columns mean RA/Dec/positional-error/flux. Agents should add catalogs
here rather than hard-coding table names in strategies."""
from dataclasses import dataclass, field

HEASARC_TAP = "https://heasarc.gsfc.nasa.gov/xamin/vo/tap"
VIZIER_TAP = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap"
# CDS Strasbourg is degraded since 2026-12-07 (security incident); use the CfA mirror.
SIMBAD_FALLBACK = "https://simbad.idia.ac.za/simbad/sim-tap"
SIMBAD_TAP = "https://simbad.cfa.harvard.edu/simbad/sim-tap"
GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap"


@dataclass
class Catalog:
    key: str
    service: str
    table: str
    ra: str
    dec: str
    name: str = "name"
    poserr: str | None = None       # positional radius (arcsec), confidence varies by survey
    poserr_default: float = 2.0     # arcsec used when poserr is None/NULL
    extra: list[str] = field(default_factory=list)
    band: str = "x-ray"
    note: str = ""


CATALOGS: dict[str, Catalog] = {c.key: c for c in [
    # --- X-ray ---
    Catalog("4xmm", HEASARC_TAP, "xmmssc", "ra", "dec", "name", "error_radius", 2.0,
            ["ep_flux", "ep_hr2", "ep_hr3", "var_flag"], note="HEASARC xmmssc (5XMM at last check, legacy CLI key 4xmm)"),
    Catalog("csc", HEASARC_TAP, "csc", "ra", "dec", "name", "error_ellipse_r0", 1.0,
            ["b_flux_ap", "hardness_ratio_hm", "var_flag"], note="Chandra Source Catalog (HEASARC mirror)"),
    Catalog("2sxps", HEASARC_TAP, "swift2sxps", "ra", "dec", "name", "error_radius", 5.0,
            ["count_rate_fb", "hardness_ratio_1", "hardness_ratio_2"], note="Swift-XRT 2SXPS point sources"),
    Catalog("erass1", HEASARC_TAP, "erass1main", "ra", "dec", "name", "error_radius", 5.0,
            ["b1_flux", "b0_detect_likelihood", "extent_likelihood"],
            note="eROSITA-DE DR1 main catalogue, HEASARC mirror (western Galactic hemisphere only)"),
    Catalog("2rxs", HEASARC_TAP, "rass2rxs", "ra", "dec", "name", None, 15.0, ["count_rate"], note="ROSAT 2RXS"),
    # --- gamma ---
    Catalog("4fgl", HEASARC_TAP, "fermilpsc", "ra", "dec", "name", None, 0.0,
            ["semi_major_axis_95", "semi_minor_axis_95", "position_angle_95", "assoc_name", "source_type",
             "variability_index", "lp_beta", "flux_1_100_gev"], band="gamma",
            note="Fermi-LAT 4FGL (latest DR on HEASARC); 95% ellipse in degrees"),
    # --- known-object checks ---
    Catalog("psrcat", HEASARC_TAP, "atnfpulsar", "ra", "dec", "name", None, 1.0, ["period", "dm"],
            band="radio", note="ATNF pulsar catalogue (HEASARC mirror; VizieR down since 2026-12-07)"),
    Catalog("gaia", GAIA_TAP, "gaiadr3.gaia_source", "ra", "dec", "source_id", None, 0.1,
            ["phot_g_mean_mag", "parallax", "parallax_over_error", "bp_rp"], band="optical"),
]}


def get(key: str) -> Catalog:
    if key not in CATALOGS:
        raise KeyError(f"unknown catalog {key!r}; known: {', '.join(CATALOGS)}")
    return CATALOGS[key]
