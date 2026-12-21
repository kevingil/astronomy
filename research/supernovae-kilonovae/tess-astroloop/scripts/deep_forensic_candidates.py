#!/usr/bin/env python3
"""Deep multi-sector PSF-centroid, light-curve, motion & catalog forensic check for id=4175, 4258, 4448."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.timeseries import LombScargle
from astropy.wcs import WCS
from astroquery.mast import Tesscut
from astroquery.vizier import Vizier
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.data.cube import standardize_cube_30m
from snkn.data.tess_ingest import fetch_tesscut_cube


def query_gaia_neighbors(ra: float, dec: float, radius_arcsec: float = 60.0) -> list[dict]:
    viz = Vizier(
        columns=["Source", "RA_ICRS", "DE_ICRS", "Gmag", "BP-RP", "Plx", "e_Plx", "PM", "RUWE", "VarFlag"],
        row_limit=25,
    )
    viz.VIZIER_SERVER = "vizier.cfa.harvard.edu"
    viz.TIMEOUT = 20
    sc = SkyCoord(ra, dec, unit="deg")
    out = []
    try:
        t = viz.query_region(sc, radius=radius_arcsec * u.arcsec, catalog="I/355/gaiadr3")
        if t and len(t[0]) > 0:
            for row in t[0]:
                s_ra = float(row["RA_ICRS"])
                s_dec = float(row["DE_ICRS"])
                sep = float(sc.separation(SkyCoord(s_ra, s_dec, unit="deg")).arcsec)
                out.append(
                    {
                        "source": str(row["Source"]),
                        "ra": round(s_ra, 6),
                        "dec": round(s_dec, 6),
                        "sep_arcsec": round(sep, 2),
                        "Gmag": round(float(row["Gmag"]), 3) if np.isfinite(row["Gmag"]) else None,
                        "BP_RP": round(float(row["BP-RP"]), 3) if np.isfinite(row["BP-RP"]) else None,
                        "Plx": round(float(row["Plx"]), 3) if np.isfinite(row["Plx"]) else None,
                        "PM": round(float(row["PM"]), 2) if np.isfinite(row["PM"]) else None,
                        "RUWE": round(float(row["RUWE"]), 3) if np.isfinite(row["RUWE"]) else None,
                        "VarFlag": str(row["VarFlag"]),
                    }
                )
            out.sort(key=lambda x: x["sep_arcsec"])
    except Exception as e:
        print(f"  [Gaia err] {e}", flush=True)
    return out


def get_wcs(c) -> WCS | None:
    hdr_s = (c.meta or {}).get("wcs_hdr")
    if not hdr_s:
        return None
    try:
        return WCS(fits.Header.fromstring(hdr_s, sep="\n"))
    except Exception:
        return None


def fit_2d_gaussian_centroid(img: np.ndarray) -> tuple[float, float, float, float]:
    """Fit 2D circular Gaussian to central 7x7 of an 11x11 difference image; returns (x, y, amp, sigma)."""
    sub = img[2:9, 2:9]
    yy, xx = np.mgrid[2:9, 2:9]
    peak_idx = np.unravel_index(int(np.argmax(sub)), sub.shape)
    y0_init = float(peak_idx[0] + 2)
    x0_init = float(peak_idx[1] + 2)
    amp_init = float(sub[peak_idx])
    bg_init = float(np.median(img))

    def loss(p):
        x0, y0, amp, sig, bg = p
        if sig < 0.35 or sig > 3.5 or amp <= 0:
            return 1e18
        model = bg + amp * np.exp(-0.5 * ((xx - x0) ** 2 + (yy - y0) ** 2) / (sig**2))
        return float(np.sum((sub - model) ** 2))

    res = minimize(
        loss,
        [x0_init, y0_init, max(amp_init, 1.0), 0.9, bg_init],
        method="Nelder-Mead",
        options={"maxiter": 600},
    )
    x0, y0, amp, sig, _ = res.x
    return float(x0), float(y0), float(amp), float(sig)


def check_4175() -> dict:
    print("\n================ FORENSIC CHECK: id=4175 (FFI_S0111_3-1_C461) ================", flush=True)
    ra, dec = 132.91405, -21.58327
    gaia = query_gaia_neighbors(ra, dec, radius_arcsec=60.0)
    print(f"  Gaia neighbors (<60\"): {len(gaia)} | closest 4: {gaia[:4]}", flush=True)

    # Check S111, S109, S99
    sec_info = {}
    for sec in [111, 109, 99, 88]:
        c = fetch_tesscut_cube(ra, dec, sector=sec, cube_id=f"CHK4175_S{sec}", size=13, retries=2)
        if c is None:
            print(f"  S{sec}: None", flush=True)
            continue
        c30 = standardize_cube_30m(c)
        if c30 is None:
            print(f"  S{sec}: std30m None", flush=True)
            continue
        ok = (c30.quality == 0) & np.isfinite(c30.time) & np.all(np.isfinite(c30.flux), axis=(1, 2))
        t = c30.time[ok]
        fl = c30.flux[ok]
        b = np.ones((13, 13), dtype=bool)
        b[3:10, 3:10] = False
        sky = np.median(fl[:, b], axis=1)
        fsub = fl - sky[:, None, None]
        st = np.median(fsub, axis=0)
        lc = np.sum(fsub[:, 5:8, 5:8], axis=(1, 2))
        r_sky = float(np.corrcoef(lc, sky)[0, 1]) if np.std(lc) > 0 and np.std(sky) > 0 else 0.0
        # Check column strap correlation along columns 5, 6, 7 in top/bottom border rows
        top_bot = np.concatenate([fsub[:, :2, 6], fsub[:, -2:, 6]], axis=1)
        col_lc = np.median(top_bot, axis=1)
        r_col = float(np.corrcoef(lc, col_lc)[0, 1]) if np.std(lc) > 0 and np.std(col_lc) > 0 else 0.0

        info = {
            "n": int(len(t)),
            "t_start": round(float(t[0]), 3),
            "t_end": round(float(t[-1]), 3),
            "sky_med": round(float(np.median(sky)), 1),
            "sky_min_max": [round(float(np.min(sky)), 1), round(float(np.max(sky)), 1)],
            "lc_3x3_med": round(float(np.median(lc)), 1),
            "lc_3x3_min_max": [round(float(np.min(lc)), 1), round(float(np.max(lc)), 1)],
            "r_sky": round(r_sky, 4),
            "r_col": round(r_col, 4),
            "max_pix_static": round(float(np.max(st[4:9, 4:9])), 1),
        }
        if sec == 111:
            # Track flux and centroid day by day across S111!
            daily = []
            t0 = t[0]
            for d in range(int(np.ceil(t[-1] - t0))):
                m = (t - t0 >= d) & (t - t0 < d + 1.0)
                if np.sum(m) < 3:
                    continue
                img_d = np.median(fsub[m], axis=0)
                # Fit Gaussian on central 11x11 (img_d[1:12, 1:12])
                x0, y0, amp, sig = fit_2d_gaussian_centroid(img_d[1:12, 1:12])
                daily.append(
                    {
                        "day": d,
                        "btjd": round(float(np.median(t[m])), 2),
                        "lc_3x3": round(float(np.median(lc[m])), 1),
                        "sky": round(float(np.median(sky[m])), 1),
                        "x_ctr": round(x0 + 1.0, 2),
                        "y_ctr": round(y0 + 1.0, 2),
                        "amp": round(amp, 1),
                        "sig": round(sig, 2),
                    }
                )
            info["daily"] = daily
            # Also print 7x7 static stamp around center (6,6)
            info["stamp_7x7"] = np.round(st[3:10, 3:10], 1).tolist()
            # Check WCS position of pixel (x_ctr, y_ctr)
            wcs = get_wcs(c)
            if wcs is not None and daily:
                med_x = float(np.median([d["x_ctr"] for d in daily]))
                med_y = float(np.median([d["y_ctr"] for d in daily]))
                sc_fit = wcs.pixel_to_world(med_x, med_y)
                info["fit_radec"] = [round(float(sc_fit.ra.deg), 5), round(float(sc_fit.dec.deg), 5)]
            # Also check 5x5 grid around raw cutout edges to see if it's an extended glint / ghost
            info["raw_edge_stats"] = {
                "row0_med": round(float(np.median(st[0, :])), 1),
                "row12_med": round(float(np.median(st[12, :])), 1),
                "col0_med": round(float(np.median(st[:, 0])), 1),
                "col12_med": round(float(np.median(st[:, 12])), 1),
                "max_full_13x13": round(float(np.max(st)), 1),
                "argmax_full_13x13": [int(v) for v in np.unravel_index(int(np.argmax(st)), st.shape)],
            }
        sec_info[f"S{sec}"] = info
        print(f"  S{sec}: med3x3={info['lc_3x3_med']} range={info['lc_3x3_min_max']} sky={info['sky_min_max']} r_sky={info['r_sky']} r_col={info['r_col']}", flush=True)
        if sec == 111:
            print("  S111 daily track:", flush=True)
            for d in info["daily"]:
                print("   ", d, flush=True)
            print("  S111 7x7 static stamp:", flush=True)
            for row in info["stamp_7x7"]:
                print("   ", row, flush=True)
            print("  S111 fit_radec:", info.get("fit_radec"), "| raw_edge:", info.get("raw_edge_stats"), flush=True)

    return {"id": 4175, "ra": ra, "dec": dec, "gaia": gaia[:6], "sectors": sec_info}


def analyze_variable_multisector(did: int, name: str, ra: float, dec: float) -> dict:
    print(f"\n================ MULTI-SECTOR PSF-CENTROID & PERIOD AUDIT: id={did} ({name}) ================", flush=True)
    gaia = query_gaia_neighbors(ra, dec, radius_arcsec=60.0)
    print(f"  Gaia neighbors (<60\"): {len(gaia)}", flush=True)
    for g in gaia[:6]:
        print("   ", g, flush=True)

    sc = SkyCoord(ra, dec, unit="deg")
    sec_tbl = Tesscut.get_sectors(coordinates=sc)
    sectors = sorted(set(int(s) for s in sec_tbl["sector"]))
    print(f"  TESS sectors ({len(sectors)}): {sectors}", flush=True)

    all_t = []
    all_lc_rel = []
    all_sec = []
    sec_summaries = []
    fit_ras, fit_decs = [], []

    for sec in sectors:
        c = fetch_tesscut_cube(ra, dec, sector=sec, cube_id=f"VAR{did}_S{sec}", size=11, retries=2)
        if c is None:
            continue
        c30 = standardize_cube_30m(c)
        if c30 is None:
            continue
        ok = (c30.quality == 0) & np.isfinite(c30.time) & np.all(np.isfinite(c30.flux), axis=(1, 2))
        t = c30.time[ok]
        fl = c30.flux[ok]
        if len(t) < 40:
            continue
        b = np.ones((11, 11), dtype=bool)
        b[2:9, 2:9] = False
        sky = np.median(fl[:, b], axis=1)
        fsub = fl - sky[:, None, None]
        st = np.median(fsub, axis=0)
        lc = np.sum(fsub[:, 4:7, 4:7], axis=(1, 2))
        st_3x3 = float(np.median(lc))
        # Guard off-chip or dead-edge sectors
        if st_3x3 < 20.0 or float(np.max(st[4:7, 4:7])) < 5.0:
            sec_summaries.append({"sec": sec, "status": "off_chip_or_faint", "st_3x3": round(st_3x3, 1), "n": int(len(t))})
            continue

        # Difference image: top 15% frames minus bottom 15% frames -> exact PSF-fit centroid of the VARIABLE signal!
        q85 = np.percentile(lc, 85)
        q15 = np.percentile(lc, 15)
        diff_img = np.median(fsub[lc >= q85], axis=0) - np.median(fsub[lc <= q15], axis=0)
        x_var, y_var, amp_var, sig_var = fit_2d_gaussian_centroid(diff_img)
        x_st, y_st, amp_st, sig_st = fit_2d_gaussian_centroid(st)

        var_ra = var_dec = st_ra = st_dec = None
        wcs = get_wcs(c)
        if wcs is not None:
            sc_v = wcs.pixel_to_world(x_var, y_var)
            sc_s = wcs.pixel_to_world(x_st, y_st)
            var_ra, var_dec = float(sc_v.ra.deg), float(sc_v.dec.deg)
            st_ra, st_dec = float(sc_s.ra.deg), float(sc_s.dec.deg)
            fit_ras.append(var_ra)
            fit_decs.append(var_dec)

        # Column strap & sky correlation
        top_bot = np.concatenate([fsub[:, :2, 5], fsub[:, -2:, 5]], axis=1)
        col_lc = np.median(top_bot, axis=1)
        r_col = float(np.corrcoef(lc, col_lc)[0, 1]) if np.std(lc) > 0 and np.std(col_lc) > 0 else 0.0
        r_sky = float(np.corrcoef(lc, sky)[0, 1]) if np.std(lc) > 0 and np.std(sky) > 0 else 0.0

        # Relative normalized flux for joint multi-sector Lomb-Scargle
        lc_rel = (lc - st_3x3) / max(st_3x3, 1.0)
        # Mild linear trend removal per sector only? Keep raw relative flux so slow periods aren't suppressed
        all_t.append(t)
        all_lc_rel.append(lc_rel)
        all_sec.append(np.full(len(t), sec))

        # Check distances from fitted variable centroid to top 3 Gaia neighbors
        gaia_seps = []
        if var_ra is not None:
            sc_fit = SkyCoord(var_ra, var_dec, unit="deg")
            for g in gaia[:3]:
                sep_g = float(sc_fit.separation(SkyCoord(g["ra"], g["dec"], unit="deg")).arcsec)
                gaia_seps.append({"source": g["source"], "G": g["Gmag"], "sep_arcsec": round(sep_g, 2)})

        # Check static centroid vs variable centroid pixel offset
        dx = x_var - x_st
        dy = y_var - y_st
        dpx = float(np.hypot(dx, dy))

        # Neighbor control: find brightest pixel in border [1:10] outside [3:8, 3:8]
        st_outer = st.copy()
        st_outer[3:8, 3:8] = -1e9
        st_outer[0, :] = -1e9; st_outer[-1, :] = -1e9; st_outer[:, 0] = -1e9; st_outer[:, -1] = -1e9
        oy, ox = np.unravel_index(int(np.argmax(st_outer)), st_outer.shape)
        nbr_lc = np.sum(fsub[:, oy - 1 : oy + 2, ox - 1 : ox + 2], axis=(1, 2))
        r_nbr = float(np.corrcoef(lc, nbr_lc)[0, 1]) if np.std(lc) > 0 and np.std(nbr_lc) > 0 else 0.0

        s_rec = {
            "sec": sec,
            "n": int(len(t)),
            "st_3x3": round(st_3x3, 1),
            "ptp": round(float(np.percentile(lc, 98) - np.percentile(lc, 2)), 1),
            "amp_pct": round(100.0 * float(np.percentile(lc, 98) - np.percentile(lc, 2)) / max(st_3x3, 1.0), 2),
            "r_sky": round(r_sky, 3),
            "r_col": round(r_col, 3),
            "r_nbr": round(r_nbr, 3),
            "var_xy": [round(x_var, 2), round(y_var, 2)],
            "st_xy": [round(x_st, 2), round(y_st, 2)],
            "dpx_var_vs_st": round(dpx, 3),
            "sig_var": round(sig_var, 2),
            "var_radec": [round(var_ra, 6), round(var_dec, 6)] if var_ra is not None else None,
            "gaia_seps": gaia_seps,
        }
        sec_summaries.append(s_rec)
        print(
            f"  S{sec:03d}: n={len(t):4d} st3x3={st_3x3:7.1f} amp={s_rec['amp_pct']:5.2f}% "
            f"r_sky={r_sky:+.2f} r_col={r_col:+.2f} r_nbr={r_nbr:+.2f} "
            f"dpx={dpx:.2f}px sig={sig_var:.2f} | seps={gaia_seps[:2]}",
            flush=True,
        )

    joint = {}
    if all_t:
        T = np.concatenate(all_t)
        Y = np.concatenate(all_lc_rel)
        # Joint Lomb-Scargle across wide period range 0.05d to 60d
        freqs = np.linspace(1.0 / 60.0, 1.0 / 0.05, 80000)
        ls = LombScargle(T, Y)
        pws = ls.power(freqs)
        # Top 8 distinct peaks (separated by > 0.5% in frequency)
        order = np.argsort(pws)[::-1]
        peaks = []
        for idx in order:
            f0 = float(freqs[idx])
            if all(abs(f0 - p["freq"]) / f0 > 0.02 for p in peaks):
                peaks.append(
                    {
                        "P_d": round(1.0 / f0, 6),
                        "freq": round(f0, 6),
                        "pow": round(float(pws[idx]), 4),
                        "fap": f"{float(ls.false_alarm_probability(pws[idx])):.2e}",
                    }
                )
            if len(peaks) >= 8:
                break

        # Check phase-folded binned curve at top period P and 2*P (to test odd/even eclipses or double-wave!)
        p1 = peaks[0]["P_d"]
        folds = {}
        for mult, lbl in [(1.0, "P"), (2.0, "2P")]:
            pm = p1 * mult
            ph = ((T - T[0]) / pm) % 1.0
            bins = np.linspace(0, 1, 21)
            meds = []
            stds = []
            for i in range(20):
                m = (ph >= bins[i]) & (ph < bins[i + 1])
                if np.sum(m) >= 3:
                    meds.append(round(float(100.0 * np.median(Y[m])), 2))
                    stds.append(round(float(100.0 * np.std(Y[m])), 2))
                else:
                    meds.append(None)
                    stds.append(None)
            folds[lbl] = {"P_d": round(pm, 6), "bin_meds_pct": meds, "med_scatter_pct": round(float(np.nanmedian([s for s in stds if s is not None])), 2)}

        # Mean variable centroid across all good sectors
        mean_ra = float(np.median(fit_ras))
        mean_dec = float(np.median(fit_decs))
        sc_mean = SkyCoord(mean_ra, mean_dec, unit="deg")
        mean_seps = []
        for g in gaia[:4]:
            sep_g = float(sc_mean.separation(SkyCoord(g["ra"], g["dec"], unit="deg")).arcsec)
            mean_seps.append({"source": g["source"], "G": g["Gmag"], "BP_RP": g["BP_RP"], "Plx": g["Plx"], "sep_arcsec": round(sep_g, 2)})

        joint = {
            "n_good_sectors": len(all_t),
            "n_total_cadences": int(len(T)),
            "baseline_days": round(float(T.max() - T.min()), 1),
            "median_var_radec": [round(mean_ra, 6), round(mean_dec, 6)],
            "radec_scatter_arcsec": [
                round(float(np.std(fit_ras) * np.cos(np.deg2rad(mean_dec)) * 3600.0), 2),
                round(float(np.std(fit_decs) * 3600.0), 2),
            ],
            "gaia_seps_from_median_var_centroid": mean_seps,
            "top_peaks": peaks,
            "folds": folds,
        }
        print(f"  >>> JOINT ({joint['n_good_sectors']} sectors, {joint['n_total_cadences']} cadences, {joint['baseline_days']}d):", flush=True)
        print(f"      Median var centroid: {joint['median_var_radec']} (scatter {joint['radec_scatter_arcsec']}\")", flush=True)
        print(f"      Seps to Gaia stars: {mean_seps}", flush=True)
        print(f"      Top LS peaks: {peaks[:5]}", flush=True)
        print(f"      Fold P  ({folds['P']['P_d']}d, scatter={folds['P']['med_scatter_pct']}%): {folds['P']['bin_meds_pct']}", flush=True)
        print(f"      Fold 2P ({folds['2P']['P_d']}d, scatter={folds['2P']['med_scatter_pct']}%): {folds['2P']['bin_meds_pct']}", flush=True)

    return {"id": did, "name": name, "ra": ra, "dec": dec, "gaia": gaia[:6], "sectors": sec_summaries, "joint": joint}


def main() -> None:
    res = {
        "cand_4175": check_4175(),
        "cand_4258": analyze_variable_multisector(4258, "FFI_S0111_3-4_C048", 149.8589, -41.1543),
        "cand_4448": analyze_variable_multisector(4448, "FFI_S0111_3-4_C334", 150.7082, -37.9960),
        "cand_4426": analyze_variable_multisector(4426, "FFI_S0111_3-4_C302", 153.6061, -34.5478),
    }
    out = ROOT / "runs" / "deep_forensic_3cands.json"
    out.write_text(json.dumps(res, indent=2, default=str))
    print(f"\nWrote {out}", flush=True)


if __name__ == "__main__":
    main()
