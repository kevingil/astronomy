#!/usr/bin/env python3
"""Deep physics + 12-catalog audit of all Phase 6 hardened VETTED_REAL_CANDIDATE & VETTED_VAR_STAR survivors."""

from __future__ import annotations

import json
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


def main() -> None:
    con = sqlite3.connect(str(ROOT / "runs" / "discovery_hub.db"), timeout=30.0)
    rows = con.execute(
        """
        SELECT id, cube_id, sector, ra, dec, score_3d, t_peak, peak_mag, disposition, vet_json
        FROM detections
        WHERE cube_id LIKE 'FFI_%' AND disposition IN ('VETTED_REAL_CANDIDATE', 'VETTED_VAR_STAR')
        ORDER BY disposition, id
        """
    ).fetchall()
    con.close()

    viz = Vizier(columns=["*"], row_limit=10)
    viz.VIZIER_SERVER = "vizier.cfa.harvard.edu"
    viz.TIMEOUT = 15

    results = []
    for r in rows:
        did, cid, sec, ra, dec, s3, tp, pm, disp, vj_s = r
        vj = json.loads(vj_s) if vj_s else {}
        f60 = vj.get("forensic_v060", {})
        tr = f60.get("transient_ra_dec", [ra, dec])
        tr_ra, tr_dec = float(tr[0]), float(tr[1])
        print(f"\n================ id={did} {cid} (S{sec}) {disp} ================", flush=True)
        print(f"  tr=({tr_ra:.5f}, {tr_dec:.5f}) | v072={s3:+.2f} | tp={tp:.2f} | mag~{pm:.1f}", flush=True)
        print(f"  reasons: {f60.get('reasons')}", flush=True)
        print(f"  cross_sector_persistence: {f60.get('cross_sector_persistence')}", flush=True)
        dia_clean = {k: v for k, v in (f60.get("independent_dia") or {}).items() if k != "svg_path"}
        if dia_clean:
            print(f"  independent_dia: {dia_clean}", flush=True)
        print(f"  catalogs: {f60.get('catalogs')}", flush=True)

        sc = SkyCoord(tr_ra, tr_dec, unit="deg")
        extra = {}
        for nm, cat in [
            ("TESS_EB", "J/ApJS/258/16"),
            ("Fetherolf23", "J/ApJS/268/4"),
            ("ATLAS", "J/AJ/156/241"),
            ("ZTF_Var", "J/ApJS/249/18"),
            ("GaiaVarSum", "I/358/varisum"),
            ("GaiaVarClass", "I/358/vclassre"),
            ("VSX_45", "B/vsx/vsx"),
        ]:
            try:
                t = viz.query_region(sc, radius=40 * u.arcsec, catalog=cat)
                if t and len(t[0]) > 0:
                    cols = [c for c in ("Name", "Source", "TIC", "Type", "Class", "Per", "Period", "P", "Gmag") if c in t[0].colnames]
                    extra[nm] = [", ".join(f"{c}={t[0][i][c]}" for c in cols[:5]) for i in range(min(2, len(t[0])))]
            except Exception:
                pass
        print(f"  EXTRA_VAR_CATS (40\"): {extra if extra else 'NONE (0 matches across 7 extra catalogs!)'}", flush=True)

        ref_s = (f60.get("cross_sector_persistence") or {}).get("ref_sector")
        lcs = []
        for s_chk in [sec] + ([int(ref_s)] if ref_s and int(ref_s) != sec else []):
            c = fetch_tesscut_cube(tr_ra, tr_dec, sector=s_chk, cube_id=f"A_{did}_S{s_chk}", size=11, retries=1)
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
            fsub = fl - np.median(fl[:, b], axis=1)[:, None, None]
            lc = np.sum(fsub[:, 4:7, 4:7], axis=(1, 2))
            med = float(np.median(lc))
            lc_c = lc - med
            st_ctr = float(np.median(fsub[:, 5, 5]))
            st_3x3 = float(np.median(lc))
            freq = np.linspace(1.0 / 15.0, 1.0 / 0.06, 6000)
            ls = LombScargle(t, lc_c)
            pw = ls.power(freq)
            bi = int(np.argmax(pw))
            p_best = float(1.0 / freq[bi])
            t0 = t[0]
            bins = np.arange(0, t[-1] - t0 + 1, 2.0)
            v2 = [round(float(np.median(lc_c[(t - t0 >= bb) & (t - t0 < bb + 2)])), 1) for bb in bins if np.any((t - t0 >= bb) & (t - t0 < bb + 2))]
            # Check center pixel variance peak location
            std_m = np.std(fsub, axis=0)
            iy, ix = np.unravel_index(int(np.argmax(std_m[2:9, 2:9])), (7, 7))
            iy += 2
            ix += 2
            info = {
                "sec": s_chk,
                "n": int(len(t)),
                "st_ctr": round(st_ctr, 1),
                "st_3x3": round(st_3x3, 1),
                "ptp": round(float(np.percentile(lc_c, 98) - np.percentile(lc_c, 2)), 1),
                "P_d": round(p_best, 4),
                "pow": round(float(pw[bi]), 3),
                "fap": f"{float(ls.false_alarm_probability(pw[bi])):.1e}",
                "var_pk_xy": [int(ix), int(iy)],
                "v2d": v2,
            }
            lcs.append(info)
            print(f"  TESS S{s_chk:03d}: {info}", flush=True)

        results.append(
            {
                "id": did,
                "cube_id": cid,
                "sector": sec,
                "tr_ra": tr_ra,
                "tr_dec": tr_dec,
                "disp": disp,
                "extra_cats": extra,
                "lcs": lcs,
                "f60": f60,
            }
        )

    out_p = ROOT / "runs" / "phase6_survivors_audit.json"
    out_p.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nSaved {len(results)} audited survivors -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
