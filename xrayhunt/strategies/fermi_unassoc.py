"""Strategy: X-ray counterparts of unassociated Fermi-LAT 4FGL sources.

Rationale: most unassociated, steady, spectrally curved 4FGL sources at
mid/high Galactic latitude are expected to be millisecond pulsars (often
'spider' binaries) or blazars. An X-ray point source inside the gamma-ray 95%
ellipse with no catalogued identity is a concrete, checkable pulsar candidate.

Pipeline (each step writes a file so workers can pick up any stage):
  1. select   -> 4FGL unassociated targets with pulsar-like gamma properties
  2. xsearch  -> X-ray sources inside each 95% ellipse (+ annulus control)
  3. vet      -> SIMBAD / Gaia / ATNF known checks per X-ray source
  4. rank     -> candidate table with reasons and failure flags
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
from astropy.table import Table, vstack

from .. import tap, xmatch
from ..geometry import in_ellipse
from ..registry import get

XCATS = ["4xmm", "csc", "2sxps", "erass1"]


def select(min_abs_b=10.0, max_semimajor_deg=0.08, max_var=24.725, require_curved=True, limit=None,
           class_filter=None) -> Table:
    c = get("4fgl")
    # HEASARC fermilpsc (4FGL-DR4) column names, aliased to the 4FGL FITS names used downstream.
    cols = "name, ra, dec, lii, bii, semi_major_axis_95, semi_minor_axis_95, position_angle_95, " \
           "assoc_name AS assoc_name_1, source_type AS class_1, variability_index, lp_beta, " \
           "lp_curve_significance AS lp_sig_curv, detection_significance AS signif_avg, " \
           "flux_1_100_gev AS flux_1000_100000"
    where = [f"ABS(bii) >= {min_abs_b}", f"semi_major_axis_95 <= {max_semimajor_deg}",
             f"variability_index <= {max_var}",
             class_filter or "(source_type IS NULL OR source_type = '' OR source_type = 'unk' OR source_type = 'spp')"]
    if require_curved:
        where.append("lp_curve_significance >= 3")
    q = f"SELECT {cols} FROM {c.table} WHERE " + " AND ".join(where) + " ORDER BY detection_significance DESC"
    t = tap.run(c.service, q)
    return t[:limit] if limit else t


def xsearch(targets: Table, catalogs=XCATS, control_scale=2.0) -> tuple[Table, list[dict]]:
    """Returns X-ray rows inside each ellipse, plus per-field stats including an
    annulus control (sources between 1x and control_scale x the ellipse,
    area-normalised) so chance coincidences are estimated in the same pointing."""
    rows, stats = [], []
    for t in targets:
        a, b, pa = float(t["semi_major_axis_95"]), float(t["semi_minor_axis_95"]), float(t["position_angle_95"])
        radius = a * control_scale * 3600
        for ck in catalogs:
            cat = get(ck)
            rec = {"fermi": str(t["name"]), "catalog": ck}
            try:
                x = tap.cone(cat, float(t["ra"]), float(t["dec"]), radius)
                rec["status"] = "ok"
            except tap.LookupFailed as e:
                rec.update(status=f"error: {e}", n_in=None, n_annulus=None)
                stats.append(rec); continue
            if len(x) == 0:
                rec.update(n_in=0, n_annulus=0, expected_chance=0.0); stats.append(rec); continue
            inside, rn = in_ellipse(float(t["ra"]), float(t["dec"]), a, b, pa, x[cat.ra], x[cat.dec])
            ann = (rn > 1.0) & (rn <= control_scale)
            area_ratio = 1.0 / (control_scale ** 2 - 1.0)
            rec.update(n_in=int(inside.sum()), n_annulus=int(ann.sum()),
                       expected_chance=round(float(ann.sum()) * area_ratio, 3))
            stats.append(rec)
            for i in np.where(inside)[0]:
                pe = x[cat.poserr][i] if cat.poserr and cat.poserr in x.colnames else None
                pe = float(pe) if pe is not None and not np.ma.is_masked(pe) and np.isfinite(pe) else cat.poserr_default
                rows.append({"fermi": str(t["name"]), "catalog": ck, "xname": str(x[cat.name][i]),
                             "ra": float(x[cat.ra][i]), "dec": float(x[cat.dec][i]), "poserr_arcsec": pe,
                             "r_norm": round(float(rn[i]), 3),
                             **{f"x_{k}": (None if np.ma.is_masked(x[k][i]) else str(x[k][i])) for k in cat.extra if k in x.colnames}})
    return Table(rows=rows) if rows else Table(), stats


def vet(xrows: Table, max_sources=None) -> list[dict]:
    out = []
    for r in (xrows[:max_sources] if max_sources else xrows):
        kc = xmatch.known_check(float(r["ra"]), float(r["dec"]), float(r["poserr_arcsec"]))
        out.append({k: (r[k].item() if hasattr(r[k], "item") else r[k]) for k in xrows.colnames} | {"known": kc})
    return out


def rank(vetted: list[dict]) -> list[dict]:
    ranked = []
    for v in vetted:
        k = v["known"]
        errors = [n for n, d in k.items() if d["status"] != "ok"]
        reasons, score = [], 0.0
        if k["psrcat"]["n"] > 0:
            reasons.append("known pulsar within 60\" -> recovery/control, not new"); score -= 10
        simbad_types = [row.get("otype", "") for row in k["simbad"]["rows"]]
        if k["simbad"]["n"] == 0 and "simbad" not in errors:
            reasons.append("no SIMBAD object within 3 sigma"); score += 2
        elif any(t.strip() in {"QSO", "BLL", "Bla", "AGN", "Sy1", "Sy2", "G"} for t in simbad_types):
            reasons.append(f"SIMBAD extragalactic type {simbad_types} -> likely blazar/AGN"); score -= 3
        elif any(t.strip() in {"Psr", "MSP"} for t in simbad_types):
            reasons.append("SIMBAD already lists a pulsar"); score -= 10
        else:
            reasons.append(f"SIMBAD types {simbad_types}")
        if k["gaia"]["n"] == 1:
            reasons.append("single Gaia counterpart (spider companion or star; check parallax/colour)"); score += 0.5
        v["score"], v["reasons"], v["lookup_errors"] = score, reasons, errors
        ranked.append(v)
    return sorted(ranked, key=lambda d: (-d["score"], d["r_norm"]))


def run_all(outdir="xrayhunt_runs/fermi_unassoc", limit=None, catalogs=XCATS, **sel):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    targets = select(limit=limit, **sel)
    targets.write(out / "targets.ecsv", overwrite=True)
    xrows, stats = xsearch(targets, catalogs)
    (out / "xsearch_stats.json").write_text(json.dumps(stats, indent=1))
    if len(xrows):
        xrows.write(out / "xray_in_ellipse.ecsv", overwrite=True)
    vetted = vet(xrows) if len(xrows) else []
    ranked = rank(vetted)
    (out / "candidates.json").write_text(json.dumps(ranked, indent=1, default=str))
    tot_in = sum(s["n_in"] or 0 for s in stats)
    tot_chance = sum(s.get("expected_chance") or 0 for s in stats)
    summary = {"n_targets": len(targets), "n_xray_in_ellipse": tot_in, "expected_chance": round(tot_chance, 2),
               "n_lookup_errors": sum(1 for s in stats if s["status"] != "ok"),
               "n_candidates_no_simbad": sum(1 for r in ranked if r["score"] >= 2)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary
