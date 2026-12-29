"""Offline unit tests for tesshunt physical models and ePSF injection."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "surveys" / "supernovae-kilonovae" / "tess-transients"))

from tesshunt.models import (
    flux_eps_to_mag,
    generate_kn_flux_curve,
    generate_sn_flux_curve,
    mag_to_flux_eps,
    make_tess_epsf,
    villar17_kilonova_mag,
)


def test_mag_flux_roundtrip():
    mags = np.array([16.0, 18.5, 20.44, 21.0])
    f = mag_to_flux_eps(mags, zp=20.44)
    assert np.allclose(flux_eps_to_mag(f, zp=20.44), mags, atol=1e-6)
    assert np.isclose(f[2], 1.0, atol=1e-6)


def test_villar17_gw170817_peak_and_fade():
    t = np.array([0.2, 1.0, 5.0, 10.0])
    m = villar17_kilonova_mag(t, dist_mpc=40.0, variant="gw170817")
    # Peak around ~17.0-17.6 mag near day 1 and fades by >2 mag by day 5-7
    assert 16.5 <= m[1] <= 17.8
    assert m[2] > m[1] + 1.5
    assert m[3] > m[2] + 1.0


def test_epsf_normalization_and_symmetry():
    psf = make_tess_epsf((17, 17), 8.0, 8.0, sigma=0.72)
    assert np.isclose(psf.sum(), 1.0, atol=1e-5)
    assert psf[8, 8] == psf.max()
    assert 0.60 <= psf[7:10, 7:10].sum() <= 0.90


def test_kn_and_sn_peak_scaling():
    t = np.linspace(1500.0, 1527.0, 1200)
    lc_kn = generate_kn_flux_curve(t, t0=1505.0, peak_mag=19.5, variant="gw170817")
    assert np.isclose(flux_eps_to_mag(lc_kn.max()), 19.5, atol=0.15)
    lc_sn = generate_sn_flux_curve(t, t0=1505.0, peak_mag=19.0, subtype="iip")
    assert np.isclose(flux_eps_to_mag(lc_sn.max()), 19.0, atol=0.15)


def test_v16_detects_kn_and_rejects_asteroid():
    from tesshunt.detectors.base import CutoutCube
    from tesshunt.detectors.v16_clean_dual_glrt import CleanDualGlrtDetectorV16
    from tesshunt.models import inject_moving_asteroid, inject_stationary_transient

    rng = np.random.default_rng(7)
    T, H, W = 600, 17, 17
    t = np.linspace(1500.0, 1512.5, T)
    base = 120.0 + rng.normal(0.0, 1.2, size=(T, H, W)).astype(np.float32)
    err = np.full_like(base, 1.2)
    qual = np.zeros(T, dtype=np.int32)

    # 1. Inject faint 19.3 mag KN at center
    lc = generate_kn_flux_curve(t, t0=1505.0, peak_mag=19.3, variant="gw170817", rng=rng)
    f_kn, fe_kn = inject_stationary_transient(base, err, t, qual, lc, 8.0, 8.0, rng=rng)
    c_kn = CutoutCube("syn_kn", t, f_kn, fe_kn, qual, (8.0, 8.0), 0.0, -40.0, 1)
    det = CleanDualGlrtDetectorV16()
    evs_kn = det.detect(c_kn)
    assert len(evs_kn) >= 1 and evs_kn[0].score > 3.5 and abs(evs_kn[0].t_peak - 1506.0) < 2.0

    # 2. Inject bright 17.5 mag moving asteroid crossing center -> must be vetoed!
    f_ast, fe_ast = inject_moving_asteroid(base, err, t, qual, 1506.0, 17.5, 8.0, 8.0, 0.8, 0.4, rng=rng)
    c_ast = CutoutCube("syn_ast", t, f_ast, fe_ast, qual, (8.0, 8.0), 0.0, -40.0, 1)
    evs_ast = det.detect(c_ast)
    assert (not evs_ast) or evs_ast[0].score < 2.5


def test_v19_detects_offnuclear_kn_and_rejects_asteroid():
    from tesshunt.detectors.base import CutoutCube
    from tesshunt.detectors.v19_offnuclear_glrt import OffNuclearVraennGlrtDetectorV19
    from tesshunt.models import inject_moving_asteroid, inject_stationary_transient

    rng = np.random.default_rng(19)
    T, H, W = 600, 17, 17
    t = np.linspace(1500.0, 1512.5, T)
    base = 120.0 + rng.normal(0.0, 1.2, size=(T, H, W)).astype(np.float32)
    err = np.full_like(base, 1.2)
    qual = np.zeros(T, dtype=np.int32)

    # 1. Inject 18.2 mag GW170817-like KN at off-nuclear offset (dx=+2.3, dy=-1.4, r=2.69 px ~ 56")
    lc = generate_kn_flux_curve(t, t0=1505.0, peak_mag=18.2, variant="gw170817", rng=rng)
    f_kn, fe_kn = inject_stationary_transient(base, err, t, qual, lc, 10.3, 6.6, rng=rng)
    c_kn = CutoutCube("syn_offnuc_kn", t, f_kn, fe_kn, qual, (8.0, 8.0), 0.0, -40.0, 1)
    det = OffNuclearVraennGlrtDetectorV19()
    evs_kn = det.detect(c_kn)
    assert len(evs_kn) >= 1 and evs_kn[0].score > 5.0
    assert abs(evs_kn[0].t_peak - 1506.0) < 2.0
    assert np.hypot(evs_kn[0].centroid_dx - 2.3, evs_kn[0].centroid_dy + 1.4) < 1.2

    # 2. Moving asteroid crossing off-nuclear ring -> must be vetoed!
    f_ast, fe_ast = inject_moving_asteroid(base, err, t, qual, 1506.0, 17.5, 10.3, 6.6, 0.8, 0.4, rng=rng)
    c_ast = CutoutCube("syn_offnuc_ast", t, f_ast, fe_ast, qual, (8.0, 8.0), 0.0, -40.0, 1)
    evs_ast = det.detect(c_ast)
    assert (not evs_ast) or evs_ast[0].score < 3.5


