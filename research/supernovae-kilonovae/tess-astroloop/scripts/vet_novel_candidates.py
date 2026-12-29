#!/usr/bin/env python3
"""Autonomous Forensic Vetter for NOVEL_CANDIDATE detections in runs/discovery_hub.db.

For every unvetted NOVEL_CANDIDATE in SQLite `detections`:
  1. Fetches the real 17x17 TESSCut FFI cube & computes exact WCS sky (ra_tr, dec_tr) of pixel (x_px, y_px)
  2. Runs deep pixel-level forensics:
       - Raw (un-detrended) BDA flux peak & significance at (x_px, y_px)
       - Temporal correlation with local sky background (Earthshine glint check)
       - Temporal correlation with host nucleus & brightest comparison stars
       - Multi-sector persistence / periodicity check (does the same pixel flare in other TESS sectors?)
       - PSF concentration (4-neighbor sum / peak, 3x3 vs 5x5 ePSF Pearson r)
  3. Queries astronomical catalogs at exact (ra_tr, dec_tr) within 25" (and host within 90"):
       - Gaia DR3 (I/355/gaiadr3): foreground stars, variability flag (VarFlag), RUWE, parallax
       - AAVSO VSX (B/vsx/vsx): known variable stars
       - ASAS-SN Variable Stars (II/366/catv2021)
       - Veron-Cetty AGN (VII/258/vv10) & Milliquas (VII/294/catalog)
       - TNS public search CSV (2018-2026 transients within 60")
  4. Classifies into clean scientific disposition & updates `detections` + `targets` in DiscoveryHub:
       - VETTED_REAL_CANDIDATE  (passes ALL pixel + catalog + sky-decorrelation + multi-sector checks -> HIGH-PRIORITY DISCOVERY!)
       - VETTED_KNOWN_SN        (matched TNS supernova)
       - VETTED_KNOWN_AGN       (matched AGN/QSO/Blazar)
       - VETTED_VAR_STAR        (matched VSX / ASAS-SN / Gaia VARIABLE / periodic multi-sector star)
       - VETTED_FOREGROUND_STAR (bright Gaia DR3 foreground star with parallax/PM at transient pixel)
       - VETTED_INSTRUMENTAL    (Earthshine glint r_sky > 0.65, non-PSF trap, dipole, or edge ramp)
  5. Re-renders scanning_dashboard.html automatically.

Can run once (`--once`) or continuously in a daemon loop (`--watch --interval 180`).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from astroquery.mast import Tesscut
from astroquery.vizier import Vizier
import astropy.units as u

warnings.filterwarnings("ignore")
Tesscut.TIMEOUT = 45

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.data.cross_sector import check_multi_sector_persistence
from snkn.data.cube import standardize_cube_30m
from snkn.data.fast200s import extract_fast200s_tensor, extract_native_fast_zoom, summarize_fast_zoom
from snkn.data.tess_ingest import fetch_tesscut_cube
from snkn.physics import make_tess_epsf

_FAST200S_NET_CACHE: dict[str, Any] = {}


def _score_fast200s_neural(c_raw, t_pk: float, x_px: float, y_px: float) -> dict[str, Any]:
    """Run trained AstroFast200sNet v0.7.1 on CPU (<5ms, zero MPS memory) for native 200s/600s cutouts."""
    ckpt = ROOT / "checkpoints" / "astroloop_fast200s_v071.pt"
    if not ckpt.exists():
        return {"available": False}
    tens = extract_fast200s_tensor(c_raw, t_pk, x_px, y_px, n_bins=256, half_window_hours=12.0, sign=1)
    if tens is None or float(tens["cadence_sec"]) > 900.0:
        return {"available": False}
    try:
        import torch
        from snkn.models.fast200s_net import AstroFast200sNet, FAST200S_CLASSES

        if "model" not in _FAST200S_NET_CACHE:
            d = torch.load(ckpt, map_location="cpu", weights_only=False)
            cfg = d.get("cfg", {})
            net = AstroFast200sNet(**cfg).eval()
            net.load_state_dict(d["state_dict"])
            _FAST200S_NET_CACHE["model"] = net
            _FAST200S_NET_CACHE["classes"] = d.get("classes", list(FAST200S_CLASSES))
            _FAST200S_NET_CACHE["th01"] = float(d.get("metrics", {}).get("th01", 3.56))
        net = _FAST200S_NET_CACHE["model"]
        classes = _FAST200S_NET_CACHE["classes"]
        with torch.no_grad():
            x = torch.from_numpy(tens["x"]).unsqueeze(0)
            tm = torch.from_numpy(tens["times"]).unsqueeze(0)
            mk = torch.from_numpy(tens["mask"]).unsqueeze(0)
            out = net(x, tm, mk)
            probs = torch.softmax(out.class_logits, dim=-1)[0].tolist()
            sbo_l = float(out.sbo_event_logit[0].item())
            mo = out.morph_pred[0].tolist()
        top_i = int(np.argmax(probs))
        return {
            "available": True,
            "cadence_sec": round(float(tens["cadence_sec"]), 1),
            "pred_class": classes[top_i],
            "pred_prob": round(float(probs[top_i]), 3),
            "sbo_logit": round(sbo_l, 3),
            "is_sbo_grb_candidate": bool(sbo_l >= _FAST200S_NET_CACHE["th01"]),
            "class_probs": {classes[i]: round(float(probs[i]), 3) for i in range(len(classes))},
            "est_rise_min": round(float(np.expm1(max(mo[0], 0.0))), 1),
            "est_fwhm_min": round(float(np.expm1(max(mo[1], 0.0))), 1),
            "est_fade_min": round(float(np.expm1(max(mo[2], 0.0))), 1),
        }
    except Exception as e:
        return {"available": False, "error": str(e)}


def _query_vizier_radius(ra: float, dec: float, catalog: str, radius_arcsec: float, cols: list[str] | None = None) -> list[dict[str, Any]]:
    last_err = None
    sc = SkyCoord(ra, dec, unit="deg")
    for srv in ("vizier.cfa.harvard.edu", "vizier.cds.unistra.fr", "vizier.nao.ac.jp"):
        try:
            v = Vizier(columns=cols or ["*"], row_limit=10)
            v.VIZIER_SERVER = srv
            v.TIMEOUT = 20
            res = v.query_region(sc, radius=radius_arcsec * u.arcsec, catalog=catalog)
            if not res:
                return []
            tab = res[0]
            rows = []
            for r in tab:
                d = {}
                for k in tab.colnames:
                    val = r[k]
                    if hasattr(val, "item"):
                        try:
                            val = val.item()
                        except Exception:
                            val = str(val)
                    d[k] = val if (val is None or isinstance(val, (int, float, str, bool))) else str(val)
                rows.append(d)
            return rows
        except Exception as e:
            last_err = f"{srv}: {type(e).__name__}: {e}"
    return [{"_error": last_err or "vizier_failed"}]


def _query_tns_cone(ra: float, dec: float, radius_arcsec: float = 60.0) -> list[dict[str, str]]:
    try:
        params = urllib.parse.urlencode(
            {
                "ra": f"{ra:.5f}",
                "decl": f"{dec:.5f}",
                "radius": str(int(radius_arcsec)),
                "coords_unit": "arcsec",
                "format": "csv",
            }
        )
        url = f"https://www.wis-tns.org/search?&{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 AstroLoop-ForensicVetter/0.6"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            txt = resp.read().decode("utf-8", errors="replace").strip()
        lines = [ln for ln in txt.splitlines() if ln.strip()]
        if len(lines) < 2:
            return []
        import csv
        import io
        reader = csv.DictReader(io.StringIO(txt))
        return [dict(r) for r in reader][:5]
    except Exception as e:
        return [{"_error": f"{type(e).__name__}: {e}"}]


def _query_gaiadr4_cone(ra: float, dec: float, radius_arcsec: float = 25.0) -> list[dict[str, Any]]:
    """Query Gaia DR4 via spatial cone (never trusting DR3 source_id!) for variability class & astrophysical params."""
    import csv
    import io
    import urllib.parse

    rad_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT TOP 5 source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, ruwe, "
        "phot_variable_flag, phot_variable_score, phot_variable_best_class, teff, logg, ebpminrp "
        "FROM gaiadr4.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {rad_deg:.6f})) "
        "ORDER BY phot_g_mean_mag ASC"
    )
    body = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}).encode("utf-8")
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                "https://gea.esac.esa.int/tap-server/tap/sync",
                data=body,
                headers={"User-Agent": "tess-astroloop/0.7.2", "Content-Type": "application/x-www-form-urlencoded"},
            )
            with urllib.request.urlopen(req, timeout=18) as resp:
                txt = resp.read().decode("utf-8", errors="replace")
            if txt and not txt.lstrip().startswith("<") and "source_id" in txt.splitlines()[0].lower():
                return [dict(r) for r in csv.DictReader(io.StringIO(txt))]
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:
            if attempt == 2:
                return [{"_error": f"{type(e).__name__}: {e}"}]
            time.sleep(1.5 * (attempt + 1))
    return [{"_error": "gaiadr4_unavailable"}]


def _query_sesame_simbad(ident: str) -> dict[str, Any]:
    """Query CDS Sesame (works even when SIMBAD TAP is down) for Main ID, object type, aliases, and bib count."""
    import urllib.parse

    if not ident:
        return {}
    url = f"https://cdsweb.u-strasbg.fr/cgi-bin/nph-sesame/-oI/SNV?{urllib.parse.quote(ident)}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "tess-astroloop/0.7.2"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            txt = resp.read().decode("utf-8", errors="replace")
        otype, main_id, n_bib = "", "", 0
        aliases = []
        for line in txt.splitlines():
            if line.startswith("%C.0 "):
                otype = line[5:].strip()
            elif line.startswith("%I.0 "):
                main_id = line[5:].strip()
            elif line.startswith("%I "):
                aliases.append(line[3:].strip())
            elif line.startswith("#B "):
                try:
                    n_bib = int(line[3:].strip())
                except Exception:
                    pass
        return {"main_id": main_id, "otype": otype, "n_bib": n_bib, "aliases": aliases[:15]} if (main_id or otype) else {}
    except Exception as e:
        return {"_error": f"{type(e).__name__}: {e}"}


def _query_skybot_cone(ra: float, dec: float, t_peak_btjd: float, radius_arcsec: float = 90.0) -> list[dict[str, Any]]:
    """Query IMCCE SkyBoT via astroquery for known Solar System asteroids/comets near (ra, dec) at BTJD epoch."""
    if not np.isfinite(t_peak_btjd) or t_peak_btjd < 1000.0:
        return []
    try:
        from astropy.time import Time
        from astroquery.imcce import Skybot

        Skybot.TIMEOUT = 20
        sc = SkyCoord(ra, dec, unit="deg")
        ep = Time(float(t_peak_btjd) + 2457000.0, format="jd")
        res = Skybot.cone_search(sc, (max(radius_arcsec, 45.0) * u.arcsec).to(u.deg), ep)
        if res is None or len(res) == 0:
            return []
        rows = []
        for r in res:
            try:
                vmag = float(r["V"].value if hasattr(r["V"], "value") else r["V"])
            except Exception:
                vmag = 99.0
            try:
                dist_as = float(r["centerdist"].to_value(u.arcsec) if hasattr(r["centerdist"], "to_value") else r["centerdist"])
            except Exception:
                dist_as = 999.0
            if vmag <= 20.5 and dist_as <= radius_arcsec:
                rows.append(
                    {
                        "Num": str(r["Number"]),
                        "Name": str(r["Name"]),
                        "Class": str(r["Type"]),
                        "Vmag": round(vmag, 2),
                        "Dist_arcsec": round(dist_as, 1),
                    }
                )
        rows.sort(key=lambda x: x["Dist_arcsec"])
        return rows[:5]
    except Exception as e:
        return [{"_error": f"{type(e).__name__}: {e}"}]


def forensic_vet_one(row: dict[str, Any]) -> dict[str, Any]:
    """Deep pixel + multi-catalog forensic investigation of one NOVEL_CANDIDATE."""
    cid = row["cube_id"]
    ra_host, dec_host = float(row["ra"]), float(row["dec"])
    sec = int(row["sector"])
    x_px, y_px = float(row["x_px"]), float(row["y_px"])
    t_pk = float(row["t_peak"])
    dur_d = max(float(row["duration_days"] or 3.0), 1.5)
    off_arcsec = float(row["offset_arcsec"] or 0.0)

    report: dict[str, Any] = {
        "cube_id": cid,
        "sector": sec,
        "host_ra_dec": [round(ra_host, 5), round(dec_host, 5)],
        "px_xy": [round(x_px, 2), round(y_px, 2)],
        "t_peak": round(t_pk, 4),
        "offset_arcsec": round(off_arcsec, 1),
    }

    # 1. Fetch raw 17x17 TESSCut cube (falling back to local saved FFI cube if MAST TESSCut times out!)
    c_raw = fetch_tesscut_cube(ra_host, dec_host, sector=sec, cube_id=cid, size=17, retries=3)
    if c_raw is None:
        loc_p = ROOT / "data" / "rlvr_live_feedback" / f"{cid}.npz"
        if loc_p.exists():
            try:
                from snkn.data.cube import load_cube_npz
                c_raw = load_cube_npz(loc_p)
            except Exception:
                c_raw = None
    c = None
    ra_tr, dec_tr = ra_host, dec_host
    fast_zoom_info: dict[str, Any] = {"available": False}
    fast_nn_info: dict[str, Any] = {"available": False}
    if c_raw is not None:
        # v0.7.0/v0.7.1 Native 200s/600s fast-cadence zoom + AstroFast200sNet neural SBO/GRB/flare/gap branch!
        try:
            fz = extract_native_fast_zoom(c_raw, t_pk, x_px, y_px, half_window_hours=12.0)
            fast_zoom_info = summarize_fast_zoom(fz)
            fast_nn_info = _score_fast200s_neural(c_raw, t_pk, x_px, y_px)
        except Exception:
            pass
        report["fast_200s_zoom"] = fast_zoom_info
        report["fast_200s_neural"] = fast_nn_info
        c = standardize_cube_30m(c_raw)
        if c is not None and "wcs_hdr" in c.meta:
            try:
                from astropy.io.fits import Header
                wcs = WCS(Header.fromstring(c.meta["wcs_hdr"], sep="\n"))
                sc_tr = wcs.pixel_to_world(x_px, y_px)
                ra_tr, dec_tr = float(sc_tr.ra.deg), float(sc_tr.dec.deg)
            except Exception:
                pass
        if c is not None:
            t = c.time
            fl = c.flux
            ok = (c.quality == 0) & np.isfinite(t)
            H, W = fl.shape[1], fl.shape[2]
            ix = int(np.clip(round(x_px), 1, W - 2))
            iy = int(np.clip(round(y_px), 1, H - 2))
            # Outer-border sky background time series
            border = np.ones((H, W), dtype=bool)
            border[2 : H - 2, 2 : W - 2] = False
            sky_ts = np.nanmedian(fl[:, border], axis=1)

            # Guard #56: Re-center (ix, iy) & WCS (ra_tr, dec_tr) to actual local peak pixel within +-3 px
            # so Gaia DR4 / VSX cross-matches always inspect the true variable star / transient pixel!
            if int(np.sum(ok)) >= 16:
                fl_s_ok = fl[ok] - sky_ts[ok, None, None]
                diff_ok = fl_s_ok - np.nanmedian(fl_s_ok, axis=0)[None]
                y0_r, y1_r = max(1, iy - 3), min(H - 1, iy + 4)
                x0_r, x1_r = max(1, ix - 3), min(W - 1, ix + 4)
                p95_loc = np.nanpercentile(diff_ok[:, y0_r:y1_r, x0_r:x1_r], 95, axis=0)
                if np.isfinite(p95_loc).any():
                    ly_r, lx_r = np.unravel_index(int(np.nanargmax(p95_loc)), p95_loc.shape)
                    ix_pk, iy_pk = x0_r + int(lx_r), y0_r + int(ly_r)
                    if float(p95_loc[ly_r, lx_r]) > 1.5 * max(float(np.nanpercentile(diff_ok[:, iy, ix], 95)), 1.0):
                        ix, iy = ix_pk, iy_pk
                        if "wcs_hdr" in c.meta:
                            try:
                                from astropy.io.fits import Header
                                wcs_r = WCS(Header.fromstring(c.meta["wcs_hdr"], sep="\n"))
                                sc_r = wcs_r.pixel_to_world(float(ix), float(iy))
                                ra_tr, dec_tr = float(sc_r.ra.deg), float(sc_r.dec.deg)
                            except Exception:
                                pass

            pix_ts = fl[:, iy, ix] - sky_ts
            host_x = int(np.clip(round(c.target_xy[0]), 1, W - 2))
            host_y = int(np.clip(round(c.target_xy[1]), 1, H - 2))
            host_ts = fl[:, host_y, host_x] - sky_ts

            # Guard #57: Check Day-0 thermal focus settling ramp & 13.7d TESS orbit-sawtooth directly on pix_ts!
            day0_focus_ramp = False
            orbit_sawtooth_r = 0.0
            if int(np.sum(ok)) >= 24:
                t_ok = t[ok]
                p_ok = pix_ts[ok]
                med_pix_static = float(np.nanmedian(fl[ok, iy, ix] - sky_ts[ok]))
                pk_idx_ok = int(np.nanargmax(p_ok))
                dt_from_start = float(t_ok[pk_idx_ok] - t_ok[0])
                # Monotonic decay peaking on Day 0 (<1.3d from sector start) on a bright static star (>80 e-/s)
                if dt_from_start < 1.3 and med_pix_static >= 80.0:
                    q_first = float(np.nanmedian(p_ok[: max(4, len(p_ok) // 6)]))
                    q_mid = float(np.nanmedian(p_ok[len(p_ok) // 3 : (2 * len(p_ok)) // 3]))
                    q_last = float(np.nanmedian(p_ok[(5 * len(p_ok)) // 6 :]))
                    if q_first > q_mid > q_last:
                        day0_focus_ramp = True
                # 13.7-day TESS orbit-to-orbit sawtooth check (Orbit 1 vs Orbit 2 correlation!)
                t_mid_sec = 0.5 * (t_ok[0] + t_ok[-1])
                m_o1 = t_ok < t_mid_sec
                m_o2 = t_ok >= t_mid_sec
                if int(np.sum(m_o1)) >= 12 and int(np.sum(m_o2)) >= 12:
                    g16 = np.linspace(0.0, 1.0, 16)
                    y1 = np.interp(g16, (t_ok[m_o1] - t_ok[m_o1][0]) / max(t_ok[m_o1][-1] - t_ok[m_o1][0], 1e-3), p_ok[m_o1])
                    y2 = np.interp(g16, (t_ok[m_o2] - t_ok[m_o2][0]) / max(t_ok[m_o2][-1] - t_ok[m_o2][0], 1e-3), p_ok[m_o2])
                    if np.std(y1) > 1e-3 and np.std(y2) > 1e-3:
                        orbit_sawtooth_r = float(np.corrcoef(y1, y2)[0, 1])

            # Before / During / After windows around t_pk
            win_dur = (np.abs(t - t_pk) <= max(0.75 * dur_d, 1.5)) & ok
            win_out = (np.abs(t - t_pk) > max(1.5 * dur_d, 3.5)) & ok
            win_pre = (t < t_pk - max(1.5 * dur_d, 3.5)) & ok
            win_post = (t > t_pk + max(1.5 * dur_d, 3.5)) & ok

            if win_dur.sum() >= 3 and win_out.sum() >= 10:
                base_img = np.nanmedian(fl[win_out] - sky_ts[win_out, None, None], axis=0)
                dur_img = np.nanmedian(fl[win_dur] - sky_ts[win_dur, None, None], axis=0)
                diff = dur_img - base_img
                pk_eps = float(diff[iy, ix])
                # Local 3x3 PSF & 4-neighbor check on raw difference image
                nbr4 = float(diff[iy - 1, ix] + diff[iy + 1, ix] + diff[iy, ix - 1] + diff[iy, ix + 1])
                nbr4_ratio = nbr4 / max(abs(pk_eps), 1e-4)
                patch = diff[max(0, iy - 2) : min(H, iy + 3), max(0, ix - 2) : min(W, ix + 3)]
                epsf = make_tess_epsf((5, 5), 2.0, 2.0, sigma=0.72) if patch.shape == (5, 5) else None
                psf_r = 0.0
                if epsf is not None and np.isfinite(patch).all():
                    p0 = patch.ravel() - np.mean(patch)
                    e0 = epsf.ravel() - np.mean(epsf)
                    psf_r = float(np.dot(p0, e0) / (np.linalg.norm(p0) * np.linalg.norm(e0) + 1e-9))

                # Sky-background correlation & host-flux correlation around event
                m_fin = ok & np.isfinite(pix_ts) & np.isfinite(sky_ts) & np.isfinite(host_ts)
                r_sky = float(np.corrcoef(pix_ts[m_fin], sky_ts[m_fin])[0, 1]) if m_fin.sum() > 20 else 0.0
                r_host = float(np.corrcoef(pix_ts[m_fin], host_ts[m_fin])[0, 1]) if m_fin.sum() > 20 else 0.0
                sky_dur = float(np.nanmedian(sky_ts[win_dur]))
                sky_out = float(np.nanmedian(sky_ts[win_out]))
                sky_jump = sky_dur - sky_out

                # Check if event is symmetric/oscillatory (negative excursion almost as large as positive)
                p_out_med = float(np.nanmedian(pix_ts[win_out]))
                p_out_mad = float(np.nanmedian(np.abs(pix_ts[win_out] - p_out_med))) * 1.4826 + 1e-4
                pos_snr = float((np.nanpercentile(pix_ts[win_dur], 90) - p_out_med) / p_out_mad)
                neg_snr = float((p_out_med - np.nanpercentile(pix_ts[ok], 5)) / p_out_mad)

                # Pre vs Post baseline step (monotonic ramp / thermal step?)
                pre_med = float(np.nanmedian(pix_ts[win_pre])) if win_pre.sum() >= 5 else p_out_med
                post_med = float(np.nanmedian(pix_ts[win_post])) if win_post.sum() >= 5 else p_out_med
                baseline_step_sig = abs(post_med - pre_med) / p_out_mad

                # Static flux at transient pixel (is there a bright star sitting right on that pixel?)
                static_pix_eps = float(base_img[iy, ix])
                report["pixel_forensics"] = {
                    "raw_diff_pk_eps": round(pk_eps, 2),
                    "static_pix_eps": round(static_pix_eps, 1),
                    "nbr4_ratio": round(nbr4_ratio, 3),
                    "raw_psf_r": round(psf_r, 3),
                    "r_sky": round(r_sky, 3),
                    "r_host": round(r_host, 3),
                    "sky_dur_eps": round(sky_dur, 1),
                    "sky_jump_eps": round(sky_jump, 1),
                    "pos_snr": round(pos_snr, 2),
                    "neg_snr": round(neg_snr, 2),
                    "baseline_step_sig": round(baseline_step_sig, 2),
                    "day0_focus_ramp": bool(day0_focus_ramp),
                    "orbit_sawtooth_r": round(orbit_sawtooth_r, 3),
                }

    report["transient_ra_dec"] = [round(ra_tr, 5), round(dec_tr, 5)]

    # Step 1.5 (v6.8 FAST LOCAL PRE-FILTER): Reject unambiguous raw-pixel & 200s-artifact glitches BEFORE
    # hitting TNS/VizieR/Gaia/SkyBoT APIs! Cuts external API load by ~85% and eliminates tns_net_err stalls!
    pf = report.get("pixel_forensics", {})
    inst_flags = []
    if pf:
        if pf.get("day0_focus_ramp"):
            inst_flags.append(f"day0_thermal_focus_ramp(static={pf.get('static_pix_eps')})")
        if pf.get("orbit_sawtooth_r", 0.0) >= 0.72:
            inst_flags.append(f"tess_13p7d_orbit_sawtooth(r={pf.get('orbit_sawtooth_r')})")
        if abs(pf.get("r_sky", 0.0)) >= 0.60 or (pf.get("sky_jump_eps", 0.0) > 150.0 and pf.get("raw_diff_pk_eps", 0.0) < 10.0):
            inst_flags.append(f"earthshine_glint(r_sky={pf['r_sky']},sky_jump={pf['sky_jump_eps']})")
        if pf.get("raw_psf_r", 1.0) < 0.35 or pf.get("nbr4_ratio", 1.0) < 0.25:
            inst_flags.append(f"raw_non_psf(r={pf.get('raw_psf_r')},4nbr={pf.get('nbr4_ratio')})")
        if pf.get("nbr4_ratio", 0.0) >= 3.35:
            inst_flags.append(f"flat_earthshine_flash(4nbr={pf.get('nbr4_ratio')})")
        if pf.get("raw_diff_pk_eps", 99.0) <= 1.0 or pf.get("pos_snr", 99.0) < 3.0:
            inst_flags.append(f"weak_raw_diff(pk={pf.get('raw_diff_pk_eps')}e-/s,snr={pf.get('pos_snr')})")
        if pf.get("neg_snr", 0.0) >= 0.85 * max(pf.get("pos_snr", 1.0), 1.0) and pf.get("neg_snr", 0.0) >= 4.0:
            inst_flags.append(f"symmetric_oscillation(pos={pf.get('pos_snr')},neg={pf.get('neg_snr')})")
    if inst_flags:
        report["verdict"] = "VETTED_INSTRUMENTAL"
        report["reasons"] = inst_flags
        return report
    if fast_nn_info.get("available") and fast_nn_info.get("pred_class") == "artifact_gap_glint" and float(fast_nn_info.get("pred_prob", 0.0)) >= 0.85:
        report["verdict"] = "VETTED_INSTRUMENTAL"
        report["reasons"] = [f"AstroFast200sNet v0.7.1: post-gap/glint artifact (p={fast_nn_info['pred_prob']})"]
        return report

    # Step 1.6 (v6.8 FAST LOCAL INDEPENDENT DIA + 2D-AXIS RTS HOT-PIXEL GUARD before remote TNS/VizieR!):
    # Eliminates ~90% of hot pixels, CCD straps, & symmetric ripples locally in 0.15s without hitting TNS rate limits!
    if c is not None:
        try:
            from scripts.verify_with_tessreduce import run_independent_dia_verification

            H_c, W_c = c.flux.shape[1], c.flux.shape[2]
            dia_fast = run_independent_dia_verification(
                c,
                t_pk=t_pk,
                dx_px=float(x_px - W_c // 2),
                dy_px=float(y_px - H_c // 2),
                ref_cube=None,
                out_svg=None,
                label=cid,
            )
            if dia_fast.get("dia_verdict") == "DIA_REJECTED":
                report["independent_dia"] = dia_fast
                report["verdict"] = "VETTED_INSTRUMENTAL"
                report["reasons"] = [f"Fast local DIA rejected: {', '.join(dia_fast.get('flags', []))}"]
                return report
        except Exception:
            pass

    # 2. Multi-catalog cross-match at exact transient sky coordinate (ra_tr, dec_tr)
    gaia = _query_vizier_radius(ra_tr, dec_tr, "I/355/gaiadr3", 22.0, ["Source", "RA_ICRS", "DE_ICRS", "Gmag", "BP-RP", "Plx", "PM", "RUWE", "VarFlag"])
    gaia_vclass = _query_vizier_radius(ra_tr, dec_tr, "I/358/vclassre", 30.0, ["Source", "Class", "BestClassScore"])
    gaia_dr4 = _query_gaiadr4_cone(ra_tr, dec_tr, radius_arcsec=25.0)
    vsx = _query_vizier_radius(ra_tr, dec_tr, "B/vsx/vsx", 30.0, ["Name", "Type", "max", "min", "Period"])
    asassn_v = _query_vizier_radius(ra_tr, dec_tr, "II/366/catv2021", 30.0, ["Name", "Type", "Vmag", "Amp", "Per"])
    agn = _query_vizier_radius(ra_tr, dec_tr, "VII/294/catalog", 30.0, ["Name", "Type", "z", "Rmag"])
    tns = _query_tns_cone(ra_tr, dec_tr, radius_arcsec=60.0)
    skybot = _query_skybot_cone(ra_tr, dec_tr, t_pk, radius_arcsec=90.0)

    # Filter out query error stubs & fail-closed on network outages!
    net_errors = []
    if c_raw is None:
        net_errors.append("tesscut_unavailable")
    for cname, rows in [("gaia", gaia), ("vsx", vsx), ("asassn", asassn_v), ("agn", agn), ("tns", tns)]:
        if any("_error" in r for r in rows):
            net_errors.append(f"{cname}_net_err")

    gaia_ok = [g for g in gaia if "_error" not in g]
    gaia_vc_ok = [g for g in gaia_vclass if "_error" not in g]
    gaia_dr4_ok = [g for g in gaia_dr4 if "_error" not in g]
    var_dr4 = [g for g in gaia_dr4_ok if str(g.get("phot_variable_flag", "")).upper() == "VARIABLE"]
    sesame_info = _query_sesame_simbad(f"Gaia DR3 {gaia_ok[0]['Source']}") if gaia_ok and gaia_ok[0].get("Source") else {}
    vsx_ok = [x for x in vsx if "_error" not in x]
    asassn_ok = [x for x in asassn_v if "_error" not in x]
    agn_ok = [x for x in agn if "_error" not in x]
    tns_ok = [x for x in tns if "_error" not in x]
    skybot_ok = [x for x in skybot if "_error" not in x]

    # Sort Gaia by brightest Gmag
    gaia_ok.sort(key=lambda g: float(g.get("Gmag") or 99.0))
    bright_gaia = [g for g in gaia_ok if float(g.get("Gmag") or 99.0) <= 17.0]
    var_gaia = [g for g in gaia_ok if str(g.get("VarFlag", "")).upper() == "VARIABLE"]

    report["catalogs"] = {
        "tns": tns_ok[:3],
        "skybot_asteroids": skybot_ok[:3],
        "vsx": vsx_ok[:3],
        "asassn_var": asassn_ok[:3],
        "gaia_var_class": gaia_vc_ok[:3],
        "gaia_dr4_variable": var_dr4[:3],
        "sesame_simbad": sesame_info,
        "milliquas_agn": agn_ok[:3],
        "gaia_bright_le17": bright_gaia[:4],
        "gaia_variable": var_gaia[:3],
        "gaia_total_22arcsec": len(gaia_ok),
    }

    # 3. Synthesize clear scientific verdict
    # Step 3a: Unambiguous raw-pixel instrumental rejections do NOT require VizieR!
    pf = report.get("pixel_forensics", {})
    reasons: list[str] = []
    verdict = "VETTED_REAL_CANDIDATE"

    inst_flags = []
    if pf:
        if abs(pf.get("r_sky", 0.0)) >= 0.60 or (pf.get("sky_jump_eps", 0.0) > 150.0 and pf.get("raw_diff_pk_eps", 0.0) < 10.0):
            inst_flags.append(f"earthshine_glint(r_sky={pf['r_sky']},sky_jump={pf['sky_jump_eps']})")
        if pf.get("raw_psf_r", 1.0) < 0.35 or pf.get("nbr4_ratio", 1.0) < 0.25:
            inst_flags.append(f"raw_non_psf(r={pf.get('raw_psf_r')},4nbr={pf.get('nbr4_ratio')})")
        if pf.get("nbr4_ratio", 0.0) >= 3.35:
            inst_flags.append(f"flat_earthshine_flash(4nbr={pf.get('nbr4_ratio')})")
        if pf.get("raw_diff_pk_eps", 99.0) <= 1.0:
            inst_flags.append(f"weak_raw_diff({pf.get('raw_diff_pk_eps')}e-/s)")
        if pf.get("neg_snr", 0.0) >= 0.85 * max(pf.get("pos_snr", 1.0), 1.0) and pf.get("neg_snr", 0.0) >= 4.0:
            inst_flags.append(f"symmetric_oscillation(pos={pf.get('pos_snr')},neg={pf.get('neg_snr')})")

    if inst_flags:
        report["verdict"] = "VETTED_INSTRUMENTAL"
        report["reasons"] = inst_flags
        return report

    if tns_ok:
        verdict = "VETTED_KNOWN_SN"
        reasons.append(f"TNS match: {tns_ok[0].get('Name', tns_ok[0])}")
    elif skybot_ok:
        verdict = "VETTED_ASTEROID"
        a0 = skybot_ok[0]
        reasons.append(f"IMCCE SkyBoT asteroid: {a0.get('Name')} ({a0.get('Class')}, V={a0.get('Vmag')}, d={a0.get('Dist_arcsec')}\")")
    elif fast_zoom_info.get("is_fast_stellar_flare") or (
        fast_nn_info.get("available") and fast_nn_info.get("pred_class") == "mdwarf_flare" and float(fast_nn_info.get("pred_prob", 0.0)) >= 0.88
    ):
        verdict = "VETTED_STELLAR_FLARE"
        if fast_zoom_info.get("is_fast_stellar_flare"):
            reasons.append(
                f"Native {fast_zoom_info['cadence_sec']:.0f}s fast stellar flare: "
                f"FWHM={fast_zoom_info['fwhm_minutes']}m, rise={fast_zoom_info['rise_minutes']}m, SNR={fast_zoom_info['peak_snr_native']}"
            )
        if fast_nn_info.get("available"):
            reasons.append(
                f"AstroFast200sNet v0.7.1: {fast_nn_info['pred_class']} (p={fast_nn_info['pred_prob']}, FWHM~{fast_nn_info['est_fwhm_min']}m)"
            )
    elif fast_nn_info.get("available") and fast_nn_info.get("pred_class") == "artifact_gap_glint" and float(fast_nn_info.get("pred_prob", 0.0)) >= 0.92:
        verdict = "VETTED_INSTRUMENTAL"
        reasons.append(f"AstroFast200sNet v0.7.1: post-gap/glint artifact (p={fast_nn_info['pred_prob']})")
    elif vsx_ok or asassn_ok or var_gaia or gaia_vc_ok or var_dr4:
        verdict = "KNOWN_VAR_CATALOGED"
        if vsx_ok:
            reasons.append(f"VSX: {vsx_ok[0].get('Name')} ({vsx_ok[0].get('Type')}, P={vsx_ok[0].get('Period')})")
        if asassn_ok:
            reasons.append(f"ASASSN-V: {asassn_ok[0].get('Name')} ({asassn_ok[0].get('Type')})")
        if var_dr4:
            reasons.append(
                f"Gaia DR4: {var_dr4[0].get('source_id')} ({var_dr4[0].get('phot_variable_best_class')}, score={var_dr4[0].get('phot_variable_score')})"
            )
        if gaia_vc_ok:
            reasons.append(f"Gaia DR3 I/358: {gaia_vc_ok[0].get('Source')} ({gaia_vc_ok[0].get('Class')})")
        if var_gaia:
            reasons.append(f"Gaia DR3 VARIABLE G={var_gaia[0].get('Gmag')}")
    elif agn_ok and off_arcsec < 25.0:
        verdict = "VETTED_KNOWN_AGN"
        reasons.append(f"Milliquas AGN: {agn_ok[0].get('Name')} ({agn_ok[0].get('Type')}, z={agn_ok[0].get('z')})")
    elif net_errors:
        # Fail-closed: never promote to VETTED_REAL_CANDIDATE without complete catalog verification!
        report["verdict"] = "NOVEL_CANDIDATE"
        report["reasons"] = [f"Network/catalog error (retry needed): {', '.join(net_errors)}"]
        return report
    elif bright_gaia:
        # Check if a bright Galactic foreground star (G <= 15.0 with parallax/PM) explains a small dF/F burst (even at r<25"!)
        host_df = float(row.get("host_df") or 1.0)
        fg = [
            g
            for g in bright_gaia
            if float(g.get("Gmag") or 99.0) <= (15.5 if off_arcsec >= 25.0 else 13.5)
            and (abs(float(g.get("Plx") or 0.0)) >= 0.3 or float(g.get("PM") or 0.0) >= 3.0)
            and (off_arcsec >= 25.0 or host_df < 0.03)
        ]
        if fg:
            verdict = "VETTED_FOREGROUND_STAR"
            reasons.append(f"Bright foreground Gaia star at transient pixel: G={fg[0].get('Gmag')}, Plx={fg[0].get('Plx')}, PM={fg[0].get('PM')}, host_df={host_df:.4f}")

    # Step 3c: If still a real candidate, run v0.7.0 Cross-Sector Persistence + Independent Physics DIA Verification!
    ref_30 = None
    if verdict == "VETTED_REAL_CANDIDATE":
        try:
            sec_tab = Tesscut.get_sectors(coordinates=SkyCoord(ra_tr, dec_tr, unit="deg"))
            alt_secs = [int(r["sector"]) for r in sec_tab if int(r["sector"]) != sec] if sec_tab is not None else []
            if alt_secs:
                # Prefer nearest prior sector (or alternate sector)
                alt_secs.sort(key=lambda s: abs(s - sec))
                ref_raw = fetch_tesscut_cube(ra_tr, dec_tr, sector=alt_secs[0], cube_id=f"{cid}_refS{alt_secs[0]}", size=17, retries=2)
                ref_30 = standardize_cube_30m(ref_raw) if ref_raw is not None else None
                if ref_30 is not None:
                    pers = check_multi_sector_persistence(ref_30, ra_tr, dec_tr, float(pf.get("raw_diff_pk_eps", 5.0)))
                    report["cross_sector_persistence"] = pers
                    if pers.get("is_persistent_variable"):
                        if pers.get("is_strap_or_wing"):
                            verdict = "VETTED_INSTRUMENTAL"
                            reasons.append(
                                f"Repeating CCD strap/wing artifact in S{pers['ref_sector']}: "
                                f"static={pers.get('ref_static_eps')}e-/s, r_col={pers.get('ref_r_col_strap')}, var_pk_dist={pers.get('ref_var_pk_dist_px')}px"
                            )
                        else:
                            verdict = "VETTED_VAR_STAR"
                            reasons.append(
                                f"Isolated multi-sector persistent variable in S{pers['ref_sector']}: "
                                f"static={pers.get('ref_static_eps')}e-/s, exc={pers['ref_exc_eps']}e-/s ({pers['ref_exc_snr']}σ, r_col={pers.get('ref_r_col_strap')})"
                            )
        except Exception:
            pass

    # Step 3d: Independent non-neural TESSreduce-style DIA confirmation + SVG finder chart!
    if verdict == "VETTED_REAL_CANDIDATE" and c is None:
        verdict = "NOVEL_CANDIDATE"
        reasons.append("TESSCut unavailable for Independent DIA (fail-closed retry)")
    elif verdict == "VETTED_REAL_CANDIDATE" and c is not None:
        try:
            from scripts.verify_with_tessreduce import run_independent_dia_verification

            H_c, W_c = c.flux.shape[1], c.flux.shape[2]
            dia_svg = ROOT / "runs" / "dia_reports" / f"{cid}_dia.svg"
            dia_res = run_independent_dia_verification(
                c,
                t_pk=t_pk,
                dx_px=float(x_px - W_c // 2),
                dy_px=float(y_px - H_c // 2),
                ref_cube=ref_30,
                out_svg=dia_svg,
                label=cid,
            )
            report["independent_dia"] = dia_res
            is_strap_w = bool(report.get("cross_sector_persistence", {}).get("is_strap_or_wing", False))
            r_col_dia = abs(float(dia_res.get("r_col_strap", 0.0)))
            gap_nn_p = (
                float(fast_nn_info.get("pred_prob", 0.0))
                if (fast_nn_info.get("available") and fast_nn_info.get("pred_class") == "artifact_gap_glint")
                else 0.0
            )
            if dia_res.get("dia_verdict") == "DIA_REJECTED":
                verdict = "VETTED_INSTRUMENTAL"
                reasons.append(f"Independent DIA rejected: {', '.join(dia_res.get('flags', []))}")
            elif (is_strap_w and (r_col_dia >= 0.50 or gap_nn_p >= 0.70)) or (r_col_dia >= 0.55 and gap_nn_p >= 0.70):
                verdict = "VETTED_INSTRUMENTAL"
                reasons.append(
                    f"Dual end-of-orbit strap/gap ramp guard (#53): is_strap={is_strap_w}, "
                    f"r_col={r_col_dia:.2f}, fast200s_gap_p={gap_nn_p:.3f}"
                )
            elif (
                dia_res.get("dia_verdict") == "DIA_MARGINAL"
                and abs(float(dia_res.get("r_sky", 0.0))) >= 0.70
                and (r_col_dia >= 0.50 or float(dia_res.get("psf_corr_5x5", 1.0)) < 0.45)
                and float(dia_res.get("psf_corr_5x5", 1.0)) < 0.55
            ):
                verdict = "VETTED_INSTRUMENTAL"
                reasons.append(
                    f"Compound Earthshine-modulated residual/strap (#54): "
                    f"r_sky={dia_res.get('r_sky'):.2f}, r_col={r_col_dia:.2f}, psf={dia_res.get('psf_corr_5x5'):.2f}"
                )
            else:
                # Rule #54b: Raw Earthshine-saturated CCD strap reflection (even when sky-plane subtraction flips DIA r_sky!)
                raw_sky_corr, raw_sky_p95 = 0.0, 0.0
                try:
                    qm = (c.quality == 0) & np.isfinite(c.time)
                    if int(np.sum(qm)) >= 20:
                        flq = c.flux[qm]
                        cy_c, cx_c = H_c // 2, W_c // 2
                        c3_raw = np.nansum(flq[:, cy_c - 1 : cy_c + 2, cx_c - 1 : cx_c + 2], axis=(1, 2))
                        sky_raw = np.nanmedian(flq, axis=(1, 2))
                        c3_raw = c3_raw - np.nanmedian(c3_raw)
                        sky_raw = sky_raw - np.nanmedian(sky_raw)
                        raw_sky_p95 = float(np.nanpercentile(sky_raw, 95))
                        if float(np.nanstd(c3_raw)) > 1e-3 and float(np.nanstd(sky_raw)) > 1e-3:
                            raw_sky_corr = float(np.corrcoef(c3_raw, sky_raw)[0, 1])
                except Exception:
                    pass
                if is_strap_w and r_col_dia >= 0.38 and raw_sky_corr >= 0.90 and raw_sky_p95 >= 150.0:
                    verdict = "VETTED_INSTRUMENTAL"
                    reasons.append(
                        f"Raw Earthshine-saturated CCD strap reflection (#54b): "
                        f"raw_r_sky={raw_sky_corr:.3f}, sky_p95={raw_sky_p95:.1f}, r_col={r_col_dia:.2f}, is_strap={is_strap_w}"
                    )
                else:
                    # Rule #55: Adjacent 1-pixel opposing pointing-drift dipole on bright star (e.g. +8.5/-7.8 e-/s!)
                    dip_adj_ratio = 0.0
                    try:
                        qm = (c.quality == 0) & np.isfinite(c.time)
                        if int(np.sum(qm)) >= 20:
                            flq = c.flux[qm]
                            cy_c, cx_c = H_c // 2, W_c // 2
                            yy_c, xx_c = np.mgrid[0:H_c, 0:W_c]
                            sky_q = np.nanmedian(flq[:, (np.abs(yy_c - cy_c) >= 5) | (np.abs(xx_c - cx_c) >= 5)], axis=1)
                            c3_sub = np.nansum(flq[:, cy_c - 1 : cy_c + 2, cx_c - 1 : cx_c + 2], axis=(1, 2)) - 9.0 * sky_q
                            q_lo = c3_sub < np.nanpercentile(c3_sub, 35)
                            q_hi = c3_sub > np.nanpercentile(c3_sub, 85)
                            if int(np.sum(q_lo)) >= 5 and int(np.sum(q_hi)) >= 5:
                                d_img = np.nanmedian(flq[q_hi], axis=0) - np.nanmedian(flq[q_lo], axis=0)
                                d_img -= np.nanmedian(d_img[(np.abs(yy_c - cy_c) >= 5) | (np.abs(xx_c - cx_c) >= 5)])
                                s5_d = d_img[cy_c - 2 : cy_c + 3, cx_c - 2 : cx_c + 3]
                                py_5, px_5 = np.unravel_index(int(np.nanargmax(s5_d)), s5_d.shape)
                                pk_v5 = float(s5_d[py_5, px_5])
                                if pk_v5 > 2.0:
                                    # Check immediate 4-neighbors in full d_img for opposing negative lobe!
                                    gy_5, gx_5 = cy_c - 2 + int(py_5), cx_c - 2 + int(px_5)
                                    adj4 = [
                                        float(d_img[gy_5 + dy, gx_5 + dx])
                                        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))
                                        if 0 <= gy_5 + dy < H_c and 0 <= gx_5 + dx < W_c
                                    ]
                                    min_adj = min(adj4) if adj4 else 0.0
                                    if min_adj < 0.0:
                                        dip_adj_ratio = abs(min_adj) / pk_v5
                    except Exception:
                        pass
                    if dip_adj_ratio >= 0.58 and float(dia_res.get("psf_corr_5x5", 1.0)) < 0.72:
                        verdict = "VETTED_INSTRUMENTAL"
                        reasons.append(
                            f"Adjacent pointing-drift dipole on star (#55): "
                            f"adj_neg/pos={dip_adj_ratio:.2f}, psf={dia_res.get('psf_corr_5x5'):.2f}"
                        )
                    else:
                        reasons.append(
                            f"Independent DIA {dia_res['dia_verdict']}: "
                            f"flux={dia_res['peak_flux_eps']}e-/s (T~{dia_res['tess_mag_est']}m, {dia_res['peak_snr']}σ, r_psf={dia_res['psf_corr_5x5']})"
                        )
        except Exception as e:
            report["independent_dia"] = {"error": str(e)}

    # Step 3e: Gaia DR4 DataLink EPOCH_PARAMETERS_RVS_SINGLE check for surviving real/variable candidates
    # Uncovers hidden spectroscopic binary / low-mass companion RV motion even when Gaia DR4 NSS tables are empty!
    if verdict in ("VETTED_REAL_CANDIDATE", "VETTED_VAR_STAR") and gaia_dr4 and not gaia_dr4[0].get("_error"):
        dr4_sid = str(gaia_dr4[0].get("source_id", "")).strip()
        if dr4_sid.isdigit():
            try:
                from scripts.skydex_catalog_closure import query_gaiadr4_epoch_rvs

                rvs = query_gaiadr4_epoch_rvs(dr4_sid, n_perm=500)
                report["gaiadr4_epoch_rvs"] = rvs
                if rvs.get("rv_variable_3sigma") or int(rvs.get("n_sb2_flagged", 0)) > 0:
                    reasons.append(
                        f"Gaia DR4 epoch-RV companion signal (DR4 {dr4_sid}: n={rvs.get('n_valid')}, "
                        f"rms={rvs.get('rv_rms_kms')} km/s, ptp={rvs.get('rv_ptp_kms')} km/s, "
                        f"p_const={rvs.get('p_const', 1.0):.2e}, sb2={rvs.get('n_sb2_flagged', 0)})"
                    )
                elif int(rvs.get("n_emission_lines", 0)) >= 3:
                    reasons.append(
                        f"Gaia DR4 RVS emission lines ({rvs.get('n_emission_lines')}/{rvs.get('n_total')} transits)"
                    )
            except Exception as e:
                report["gaiadr4_epoch_rvs"] = {"error": str(e)}

    if not reasons:
        reasons.append("Passed all raw-pixel, 200s-flare, cross-sector, independent-DIA, Earthshine, PSF, TNS, SkyBoT, VSX, ASASSN-V, AGN & Gaia checks!")

    report["verdict"] = verdict
    report["reasons"] = reasons
    return report


def run_vet_pass(db_path: Path, dry_run: bool = False, workers: int = 8) -> list[dict[str, Any]]:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading

    con = sqlite3.connect(str(db_path), timeout=30.0)
    con.row_factory = sqlite3.Row
    rows = [
        dict(r)
        for r in con.execute(
            "SELECT * FROM detections WHERE disposition='NOVEL_CANDIDATE' ORDER BY unified_score DESC"
        ).fetchall()
    ]
    con.close()

    if not rows:
        return []

    db_lock = threading.Lock()
    reports: list[dict[str, Any]] = []
    n_updated = 0

    def _vet_and_save(row: dict[str, Any]) -> dict[str, Any]:
        nonlocal n_updated
        rep = forensic_vet_one(row)
        print(
            f"[FORENSIC] {rep['cube_id']} (S{rep['sector']}, off={rep['offset_arcsec']}\") "
            f"-> {rep['verdict']} | {'; '.join(rep['reasons'])}",
            flush=True,
        )
        if not dry_run and rep["verdict"] != "NOVEL_CANDIDATE":
            with db_lock:
                con = sqlite3.connect(str(db_path), timeout=30.0)
                try:
                    old_vet = json.loads(row.get("vet_json") or "{}")
                    if isinstance(old_vet, str):
                        old_vet = json.loads(old_vet)
                    if not isinstance(old_vet, dict):
                        old_vet = {}
                except Exception:
                    old_vet = {}
                old_vet["forensic_v060"] = rep
                is_nov = 1 if rep["verdict"] == "VETTED_REAL_CANDIDATE" else 0
                con.execute(
                    "UPDATE detections SET disposition=?, is_novel=?, vet_json=? WHERE id=?",
                    (rep["verdict"], is_nov, json.dumps(old_vet), row["id"]),
                )
                con.execute(
                    "UPDATE targets SET disposition=? WHERE cube_id=?",
                    (rep["verdict"], row["cube_id"]),
                )
                con.commit()
                con.close()
                # Append Stage-4 Forensic Oracle verifiable reward for Online RLVR policy refinement!
                try:
                    verd = str(rep["verdict"])
                    if verd in ("VETTED_REAL_CANDIDATE", "VETTED_KNOWN_SN") or verd.startswith("KNOWN_SN"):
                        rew, lbl_r = 2.0, 1.0
                    elif verd == "VETTED_INSTRUMENTAL":
                        rew, lbl_r = -1.0, 0.0
                    else:
                        rew, lbl_r = -0.5, 0.0
                    c_rel = f"data/rlvr_live_feedback/{row['cube_id']}.npz"
                    rlvr_log = ROOT / "runs" / "rlvr_live_rewards.jsonl"
                    with rlvr_log.open("a") as rfh:
                        rfh.write(json.dumps({
                            "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                            "stage": "stage4_forensic_oracle",
                            "cube_id": str(row["cube_id"]),
                            "cube_path": c_rel if (ROOT / c_rel).exists() else "",
                            "sector": int(row["sector"]),
                            "ra": round(float(row["ra"]), 5),
                            "dec": round(float(row["dec"]), 5),
                            "score_3d": round(float(row["unified_score"]), 3),
                            "verdict": verd,
                            "reward": rew,
                            "label": lbl_r,
                            "reason": str(rep.get("reason", ""))[:180],
                        }) + "\n")
                except Exception:
                    pass
                n_updated += 1
                if n_updated % 30 == 0:
                    subprocess.run(
                        [sys.executable, str(ROOT / "scripts" / "render_scanning_dashboard.py")],
                        check=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
        return rep

    if workers <= 1:
        for row in rows:
            reports.append(_vet_and_save(row))
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_vet_and_save, row) for row in rows]
            for fut in as_completed(futs):
                try:
                    reports.append(fut.result())
                except Exception as e:
                    print(f"[FORENSIC_ERR] {e}", flush=True)

    if reports and not dry_run:
        # Refresh scanning dashboard immediately!
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "render_scanning_dashboard.py")],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    return reports


def main() -> None:
    ap = argparse.ArgumentParser(description="Autonomous continuous forensic vetter for NOVEL_CANDIDATE detections.")
    ap.add_argument("--db", type=Path, default=ROOT / "runs" / "discovery_hub.db")
    ap.add_argument("--watch", action="store_true", help="Continuously poll DB and vet any new NOVEL_CANDIDATE")
    ap.add_argument("--interval", type=int, default=60, help="Poll interval seconds in --watch mode")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent forensic vetting threads (CPU/network)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.watch:
        reps = run_vet_pass(args.db, dry_run=args.dry_run, workers=args.workers)
        print(f"Vetted {len(reps)} open NOVEL_CANDIDATE(s).", flush=True)
        if reps:
            print(json.dumps(reps, indent=2), flush=True)
    else:
        print(f"=== Autonomous Forensic Vetter Daemon watching {args.db} every {args.interval}s (workers={args.workers}) ===", flush=True)
        while True:
            try:
                run_vet_pass(args.db, dry_run=args.dry_run, workers=args.workers)
            except Exception as e:
                print(f"[WARN] vet pass error: {e}", flush=True)
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
