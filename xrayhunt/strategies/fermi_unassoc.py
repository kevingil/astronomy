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

import math

import numpy as np
from astropy.table import Table

from .. import evidence, tap, xmatch
from ..controls import shifted
from ..geometry import in_ellipse, sep_deg
from ..registry import get

XCATS = ["4xmm", "csc", "2sxps", "erass1"]


def select(
    min_abs_b=10.0,
    max_semimajor_deg=0.08,
    max_var=27.69,
    require_curved=True,
    limit=None,
    class_filter=None,
    offset=0,
) -> Table:
    if not (0 <= min_abs_b <= 90 and 0 < max_semimajor_deg <= 90 and max_var >= 0):
        raise ValueError("Invalid latitude, semimajor axis or variability cut")
    c = get("4fgl")
    # HEASARC fermilpsc (4FGL-DR4) column names, aliased to the 4FGL FITS names used downstream.
    cols = (
        "name, ra, dec, lii, bii, semi_major_axis_95, semi_minor_axis_95, position_angle_95, "
        "assoc_name AS assoc_name_1, source_type AS class_1, variability_index, lp_beta, "
        "lp_curve_significance AS lp_sig_curv, detection_significance AS signif_avg, "
        "flux_1_100_gev AS flux_1000_100000"
    )
    where = [
        f"ABS(bii) >= {min_abs_b}",
        f"semi_major_axis_95 <= {max_semimajor_deg}",
        f"variability_index <= {max_var}",
        class_filter
        or "(source_type IS NULL OR source_type = '' OR source_type = 'unk') AND (assoc_name IS NULL OR assoc_name = '')",
    ]
    if require_curved:
        where.append("lp_curve_significance >= 3")
    q = (
        f"SELECT {cols} FROM {c.table} WHERE "
        + " AND ".join(where)
        + " ORDER BY detection_significance DESC, name"
    )
    t = tap.run(c.service, q)
    return t[offset : offset + limit if limit is not None else None]


def xsearch(targets: Table, catalogs=XCATS, control_scale=2.0, seed=0) -> tuple[Table, list[dict]]:
    """Returns X-ray rows inside each ellipse, plus per-field stats including an
    annulus control (sources between 1x and control_scale x the ellipse,
    area-normalised) so chance coincidences are estimated in the same pointing."""
    if control_scale <= 1:
        raise ValueError("Control scale must exceed one")
    rows, stats = [], []
    for index, t in enumerate(targets):
        a, b, pa = (
            float(t["semi_major_axis_95"]),
            float(t["semi_minor_axis_95"]),
            float(t["position_angle_95"]),
        )
        if not 0 < b <= a or not np.isfinite([a, b, pa]).all():
            raise ValueError(f"Invalid ellipse for {t['name']}")
        radius = a * max(control_scale, 4.01) * 3600
        offsets = shifted(float(t["ra"]), float(t["dec"]), 2 * a * 3600, 3 * a * 3600, seed + index)

        for ck in catalogs:
            cat = get(ck)
            rec = {"fermi": str(t["name"]), "catalog": ck}
            try:
                x = tap.cone(cat, float(t["ra"]), float(t["dec"]), radius)
                rec["status"] = "ok"
            except tap.LookupFailed as e:
                rec.update(status=f"error: {e}", n_in=None, n_annulus=None)
                stats.append(rec)
                continue
            if len(x) == 0:
                rec.update(n_in=0, n_annulus=0, expected_chance=0.0, shifted_mean=0.0)
                stats.append(rec)
                continue
            inside, rn = in_ellipse(
                float(t["ra"]), float(t["dec"]), a, b, pa, x[cat.ra], x[cat.dec]
            )
            shifted_counts = np.zeros(len(offsets), dtype=int)
            for i in range(0, len(x), 512):
                chunk = x[i : i + 512]
                hits, _ = in_ellipse(
                    offsets.ra.deg[:, None],
                    offsets.dec.deg[:, None],
                    a,
                    b,
                    pa,
                    chunk[cat.ra],
                    chunk[cat.dec],
                )
                shifted_counts += hits.sum(axis=1)
            rec["shifted_mean"] = float(shifted_counts.mean())
            ann = (rn > 1.0) & (rn <= control_scale)
            area_ratio = 1.0 / (control_scale**2 - 1.0)
            rec.update(
                n_in=int(inside.sum()),
                n_annulus=int(ann.sum()),
                expected_chance=float(ann.sum()) * area_ratio,
            )
            stats.append(rec)
            for i in np.where(inside)[0]:
                pe = x[cat.poserr][i] if cat.poserr and cat.poserr in x.colnames else None
                pe = (
                    float(pe)
                    if pe is not None and not np.ma.is_masked(pe) and np.isfinite(pe) and pe > 0
                    else cat.poserr_default
                )
                rows.append(
                    {
                        "fermi": str(t["name"]),
                        "catalog": ck,
                        "xname": str(x[cat.name][i]),
                        "ra": float(x[cat.ra][i]),
                        "dec": float(x[cat.dec][i]),
                        "poserr_arcsec": pe,
                        "r_norm": round(float(rn[i]), 3),
                        **{
                            f"x_{k}": (None if np.ma.is_masked(x[k][i]) else str(x[k][i]))
                            for k in cat.extra
                            if k in x.colnames
                        },
                    }
                )
    return Table(rows=rows) if rows else Table(), stats


def vet(xrows: Table, max_sources=None) -> list[dict]:
    out = []
    for r in xrows[:max_sources] if max_sources else xrows:
        kc = xmatch.known_check(float(r["ra"]), float(r["dec"]), float(r["poserr_arcsec"]))
        out.append(
            {
                k: None
                if np.ma.is_masked(r[k])
                else (r[k].item() if hasattr(r[k], "item") else r[k])
                for k in xrows.colnames
            }
            | {"known": kc}
        )
    return out


def distance(a, b):
    return float(sep_deg(float(a["ra"]), float(a["dec"]), float(b["ra"]), float(b["dec"])) * 3600)


def groups(rows):
    """Greedy complete-link positional groups. Never chain through a blurry detection."""
    by_field = {}
    for row in sorted(rows, key=lambda x: (x["poserr_arcsec"], x["catalog"], x["xname"])):
        grouped = by_field.setdefault(row["fermi"], [])
        compatible = []
        for group in grouped:
            if any(r["catalog"] == row["catalog"] for r in group):
                continue
            if all(
                distance(row, r)
                <= min(5, max(1, math.hypot(row["poserr_arcsec"], r["poserr_arcsec"])))
                for r in group
            ):
                compatible.append(group)
        if compatible:
            min(compatible, key=lambda g: distance(row, g[0])).append(row)
        else:
            grouped.append([row])
    return [group for groups_in_field in by_field.values() for group in groups_in_field]


def rank(vetted: list[dict], failed_fields=()) -> list[dict]:
    """One record per proposed source per field. Keep every member's evidence."""
    failed_fields = set(failed_fields) | {
        r["fermi"] for r in vetted if any(d["status"] != "ok" for d in r["known"].values())
    }
    ranked = []
    for group in groups(vetted):
        v = group[0].copy()
        checks = [r["known"] for r in group]
        errors = sorted({name for k in checks for name, d in k.items() if d["status"] != "ok"})
        types = {row.get("otype", "").strip() for k in checks for row in k["simbad"]["rows"]}
        atnf = any(k["psrcat"]["n"] for k in checks)
        reasons = []
        score = 0
        if len(group) > 1:
            score += 1
            reasons.append("consistent X-ray positions in multiple catalogs")
        if atnf or types & {"Psr", "MSP"}:
            score -= 10
            reasons.append("pulsar nearby, verify positional association")
        if types & {"QSO", "BLL", "Bla", "AGN", "Sy1", "Sy2", "G"}:
            score -= 3
            reasons.append("extragalactic alternative")
        empty = all(k["simbad"]["status"] == "ok" and k["simbad"]["n"] == 0 for k in checks)
        if empty:
            score += 2
            reasons.append("no SIMBAD matches in group")
        if v["fermi"] in failed_fields or errors:
            reasons.append("incomplete field, retry before ranking")
            score = None
        v.update(
            score=score,
            reasons=reasons,
            lookup_errors=errors,
            detections=group,
            eligible=score is not None and score >= 2 and empty and not atnf,
        )
        ranked.append(v)
    return sorted(ranked, key=lambda d: (d["score"] is None, -(d["score"] or 0), d["r_norm"]))


def run_all(
    outdir="xrayhunt_runs/fermi_unassoc",
    limit=None,
    catalogs=XCATS,
    offset=0,
    seed=0,
    replay_tap=None,
    **sel,
):
    if (
        offset < 0
        or seed < 0
        or (limit is not None and limit < 1)
        or not catalogs
        or len(set(catalogs)) != len(catalogs)
    ):
        raise ValueError("Invalid range, seed or catalog list")
    for key in catalogs:
        if get(key).band != "x-ray":
            raise ValueError(f"Expected X-ray catalog: {key}")
    with evidence.run(
        outdir,
        strategy="fermi-unassoc",
        offset=offset,
        limit=limit,
        catalogs=catalogs,
        seed=seed,
        replay_tap=replay_tap,
        selection=sel,
    ) as out:
        targets = select(limit=limit, offset=offset, **sel)
        targets.write(out / "targets.ecsv")
        xrows, stats = xsearch(targets, catalogs, seed=seed + offset)
        evidence.write(out / "xsearch_stats.json", stats)
        if len(xrows):
            xrows.write(out / "xray_in_ellipse.ecsv")
        vetted = vet(xrows)
        errors = [s for s in stats if s["status"] != "ok"]
        errors.extend(
            {"fermi": r["fermi"], "xname": r["xname"], "catalog": k, "status": d["status"]}
            for r in vetted
            for k, d in r["known"].items()
            if d["status"] != "ok"
        )
        failed = {s["fermi"] for s in errors}
        ranked = rank(vetted, failed)
        evidence.write(out / "candidates.json", ranked)
        evidence.write(out / "errors.json", errors)
        complete = [s for s in stats if s["fermi"] not in failed]
        # Counts and controls use catalog rows, not deduplicated source groups.
        summary = {
            "n_targets": len(targets),
            "retry_fields": sorted(failed),
            "n_lookup_errors": len(errors),
            "n_xray_in_ellipse": sum(s["n_in"] for s in complete),
            "expected_chance": round(sum(s["expected_chance"] for s in complete), 2),
            "shifted_mean": sum(s["shifted_mean"] for s in complete),
            "n_groups": sum(r["score"] is not None for r in ranked),
            "n_candidates_no_simbad": sum(r["eligible"] for r in ranked),
        }
        evidence.write(out / "summary.json", summary)
        return summary
