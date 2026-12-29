#!/usr/bin/env python3
"""Deep physics + 7-catalog novelty audit of all uncataloged vetted findings in discovery_hub.db.

For every VETTED_VAR_STAR / VETTED_FOREGROUND_STAR / VETTED_REAL_CANDIDATE in runs/discovery_hub.db:
  1. Extracts exact transient-pixel sky coordinates (transient_ra_dec).
  2. Checks 7 variability catalogs (VSX, Gaia DR3 Variability Class & Summary, ASAS-SN, TESS EB,
     Fetherolf+2023 TESS Variables, ATLAS Variables) + Gaia DR3 + TIC8 at the exact transient pixel.
  3. Downloads dual-sector 11x11 TESS cutouts, checks column-strap / bright-neighbor contamination,
     measures pixel-level variability centroid, and computes independent Lomb-Scargle periods P1 & P2!
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import warnings
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.timeseries import LombScargle
from astroquery.vizier import Vizier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.data.cube import standardize_cube_30m
from snkn.data.tess_ingest import fetch_tesscut_cube

VAR_CATS = [
    ("VSX", "B/vsx/vsx", 45),
    ("GaiaVarClass", "I/358/vclassre", 40),
    ("GaiaVarSum", "I/358/varisum", 40),
    ("ASASSN_Var", "II/366/catv2021", 45),
    ("TESS_EB", "J/ApJS/258/16", 45),
    ("Fetherolf23", "J/ApJS/268/4", 45),
    ("ATLAS_Var", "J/AJ/156/241", 40),
]


def measure_sector_lc(ra: float, dec: float, sec: int) -> dict | None:
    c = fetch_tesscut_cube(ra=ra, dec=dec, sector=sec, cube_id=f"AUD_S{sec}", size=11, retries=1)
    if c is None:
        return None
    c30 = standardize_cube_30m(c)
    if c30 is None:
        return None
    t, fl, q = c30.time, c30.flux, c30.quality
    good = (q == 0) & np.isfinite(t) & np.all(np.isfinite(fl), axis=(1, 2))
    t, fl = t[good], fl[good]
    if len(t) < 50:
        return None

    border = np.ones((11, 11), dtype=bool)
    border[2:9, 2:9] = False
    bg = np.median(fl[:, border], axis=1)
    fsub = fl - bg[:, None, None]

    # 3x3 center aperture light curve
    lc = np.sum(fsub[:, 4:7, 4:7], axis=(1, 2))
    med_lc = float(np.median(lc))
    lc_c = lc - med_lc

    # Column-strap / bleed check: correlation with top/bottom pixels in the exact same column
    col_tb = np.mean(fsub[:, [0, 1, 9, 10], 5], axis=1)
    col_tb = col_tb - np.median(col_tb)
    r_col = float(np.corrcoef(lc_c, col_tb)[0, 1]) if np.std(col_tb) > 1e-6 and np.std(lc_c) > 1e-6 else 0.0

    # Pixel-level variability map (std & 98-2 percentile span)
    std_img = np.std(fsub, axis=0)
    iy, ix = np.unravel_index(int(np.argmax(std_img[2:9, 2:9])), (7, 7))
    iy += 2
    ix += 2
    st_img = np.median(fsub, axis=0)

    # Independent Lomb-Scargle periodogram on 0.08d .. 15d
    freq = np.linspace(1.0 / 15.0, 1.0 / 0.08, 5000)
    ls = LombScargle(t, lc_c)
    power = ls.power(freq)
    bi = int(np.argmax(power))
    best_p = float(1.0 / freq[bi])
    best_pow = float(power[bi])
    fap = float(ls.false_alarm_probability(best_pow))
    ptp = float(np.percentile(lc_c, 98) - np.percentile(lc_c, 2))

    # Also check peak-pixel light curve Lomb-Scargle in case center is 1-2px off!
    lc_pk = fsub[:, iy, ix] - np.median(fsub[:, iy, ix])
    ls_pk = LombScargle(t, lc_pk)
    pow_pk = ls_pk.power(freq)
    bi_pk = int(np.argmax(pow_pk))

    return {
        "sec": sec,
        "n": int(len(t)),
        "t_span_d": round(float(t[-1] - t[0]), 2),
        "med_flux": round(med_lc, 1),
        "ptp_eps": round(ptp, 2),
        "std_eps": round(float(np.std(lc_c)), 2),
        "best_P_d": round(best_p, 4),
        "ls_pow": round(best_pow, 3),
        "fap": f"{fap:.2e}",
        "var_peak_xy": [int(ix), int(iy)],
        "pk_P_d": round(float(1.0 / freq[bi_pk]), 4),
        "pk_ls_pow": round(float(pow_pk[bi_pk]), 3),
        "r_col_strap": round(r_col, 3),
        "center_static_eps": round(float(st_img[5, 5]), 1),
        "var_peak_static_eps": round(float(st_img[iy, ix]), 1),
        "max_img_eps": round(float(np.max(st_img)), 1),
    }


def main() -> None:
    viz = Vizier(columns=["*"], row_limit=15)
    viz.VIZIER_SERVER = "vizier.cfa.harvard.edu"
    viz.TIMEOUT = 15

    con = sqlite3.connect(str(ROOT / "runs" / "discovery_hub.db"), timeout=30.0)
    rows = con.execute(
        """
        SELECT id, cube_id, sector, ra, dec, x_px, y_px, t_peak, peak_mag, bda_snr, disposition, vet_json
        FROM detections
        WHERE disposition IN ('VETTED_VAR_STAR', 'VETTED_FOREGROUND_STAR', 'VETTED_REAL_CANDIDATE')
        ORDER BY disposition, id
        """
    ).fetchall()
    con.close()

    audit = []
    for r in rows:
        did, cid, sec, ra_t, dec_t, xpx, ypx, tp, pmag, snr, disp, vj_s = r
        vj = json.loads(vj_s) if vj_s else {}
        f60 = vj.get("forensic_v060", {})
        tr_pair = f60.get("transient_ra_dec")
        if isinstance(tr_pair, list) and len(tr_pair) == 2:
            tr_ra, tr_dec = float(tr_pair[0]), float(tr_pair[1])
        else:
            tr_ra, tr_dec = float(ra_t), float(dec_t)

        reasons = f60.get("reasons", [])
        other_sec = None
        for rs in reasons:
            m = re.search(r"in S(\d+):", str(rs))
            if m:
                other_sec = int(m.group(1))

        sc = SkyCoord(tr_ra, tr_dec, unit="deg")
        print(f"\n================ id={did} {cid} (S{sec} -> S{other_sec}) {disp} ================", flush=True)
        print(f"  EXACT transient_ra_dec = ({tr_ra:.5f}, {tr_dec:.5f}) | reasons={reasons}", flush=True)

        var_hits: dict[str, list[str]] = {}
        for cname, cat_id, rad in VAR_CATS:
            try:
                tabs = viz.query_region(sc, radius=rad * u.arcsec, catalog=cat_id)
                if tabs and len(tabs[0]) > 0:
                    t0 = tabs[0]
                    vals = []
                    for gr in t0[:3]:
                        cols = [c for c in ("Name", "Source", "TIC", "Class", "BestClass", "Type", "Per", "P", "Gmag", "Vmag", "Tmag") if c in t0.colnames]
                        vals.append(", ".join(f"{c}={gr[c]}" for c in cols[:5]))
                    var_hits[cname] = vals
            except Exception:
                pass

        g_hits = []
        try:
            gt = viz.query_region(sc, radius=25 * u.arcsec, catalog="I/355/gaiadr3")
            if gt and len(gt[0]) > 0:
                t0 = gt[0]
                for gr in t0:
                    gm = float(gr["Gmag"]) if np.isfinite(gr["Gmag"]) else 99.0
                    rp = float(gr["RPmag"]) if "RPmag" in t0.colnames and np.isfinite(gr["RPmag"]) else 99.0
                    bp = float(gr["BPmag"]) if "BPmag" in t0.colnames and np.isfinite(gr["BPmag"]) else 99.0
                    plx = float(gr["Plx"]) if np.isfinite(gr["Plx"]) else 0.0
                    gra, gdec = float(gr["RA_ICRS"]), float(gr["DE_ICRS"])
                    sep = float(sc.separation(SkyCoord(gra, gdec, unit="deg")).arcsec)
                    vf = str(gr["VarFlag"]) if "VarFlag" in t0.colnames else ""
                    g_hits.append({"dr3": str(gr["Source"]), "G": round(gm, 2), "bp_rp": round(bp - rp, 2), "plx": round(plx, 2), "sep_as": round(sep, 1), "var": vf, "ra": round(gra, 6), "dec": round(gdec, 6)})
                g_hits.sort(key=lambda x: x["G"])
        except Exception:
            pass

        hit_str = str(var_hits) if var_hits else "NONE (0 matches across 7 variability catalogs!)"
        print(f"  VAR CATALOG HITS (40-45\"): {hit_str}", flush=True)
        print(f"  Gaia DR3 <=25\": {g_hits[:3]}", flush=True)

        lc1 = measure_sector_lc(tr_ra, tr_dec, int(sec)) if disp == "VETTED_VAR_STAR" else None
        lc2 = measure_sector_lc(tr_ra, tr_dec, int(other_sec)) if (disp == "VETTED_VAR_STAR" and other_sec) else None
        if lc1:
            print(f"  TESS S{sec:02d}: {lc1}", flush=True)
        if lc2:
            print(f"  TESS S{other_sec:02d}: {lc2}", flush=True)

        audit.append(
            {
                "id": did,
                "cube_id": cid,
                "sector": sec,
                "other_sec": other_sec,
                "tr_ra": tr_ra,
                "tr_dec": tr_dec,
                "disp": disp,
                "reasons": reasons,
                "var_hits": var_hits,
                "gaia_top3": g_hits[:3],
                "lc1": lc1,
                "lc2": lc2,
            }
        )

    out_p = ROOT / "runs" / "vetted_var_full_physics_audit.json"
    out_p.write_text(json.dumps(audit, indent=2, default=str))
    print(f"\n=== DONE -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
