"""xrayhunt CLI. Every command prints JSON to stdout so agents can parse it."""

from __future__ import annotations

import argparse
import json
import sys

from . import controls, evidence, tap, xmatch
from .registry import CATALOGS, get


def _print(obj):
    json.dump(obj, sys.stdout, indent=1, default=str)
    print()


def _tab(t, n):
    return [dict(zip(t.colnames, [str(v) for v in row])) for row in t[:n]]


def main(argv=None):
    p = argparse.ArgumentParser(prog="xrayhunt")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("catalogs", help="list registered catalogs")
    c = sub.add_parser("columns", help="list a catalog's columns from TAP_SCHEMA")
    c.add_argument("catalog")
    c = sub.add_parser("cone", help="cone search one catalog")
    c.add_argument("catalog")
    c.add_argument("ra", type=float)
    c.add_argument("dec", type=float)
    c.add_argument("--radius", type=float, default=30, help="arcsec")
    c.add_argument("--max", type=int, default=50)
    c = sub.add_parser("adql", help="raw ADQL against a catalog's service")
    c.add_argument("catalog")
    c.add_argument("query")
    c = sub.add_parser("known", help="SIMBAD+Gaia+ATNF known-object check at a position")
    c.add_argument("ra", type=float)
    c.add_argument("dec", type=float)
    c.add_argument("--err", type=float, default=2.0)
    c = sub.add_parser("verify", help="Verify a run directory against its SHA-256 manifest")
    c.add_argument("directory")
    c = sub.add_parser("hardness", help="Descriptive background-subtracted count hardness")
    for key in ("soft", "hard", "off-soft", "off-hard"):
        c.add_argument("--" + key, type=int, required=True)
    c.add_argument(
        "--alpha",
        type=float,
        required=True,
        help="Source to background effective exposure-area ratio",
    )
    c = sub.add_parser(
        "stellar", help="Compare rest-frame 2–10 keV luminosity with stellar binaries"
    )
    for key, unit in [
        ("z", "redshift"),
        ("mass", "solar masses"),
        ("sfr", "solar masses/year"),
        ("luminosity", "erg/s"),
    ]:
        c.add_argument("--" + key, type=float, required=True, help=unit)
    strategies = sub.add_parser("hunt").add_subparsers(dest="strategy", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--limit", type=int)
    common.add_argument("--offset", type=int, default=0)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--out")
    common.add_argument(
        "--replay-tap", help="Use exact TAP queries from a verified run, without network fallback"
    )
    c = strategies.add_parser("fermi-unassoc", parents=[common])
    c.add_argument("--min-abs-b", type=float, default=10)
    c.add_argument("--max-semimajor", type=float, default=0.08)
    c.add_argument("--catalogs", default="4xmm,csc,2sxps,erass1")
    c = strategies.add_parser("chandra-recurrent-agn", parents=[common])
    c.add_argument("--manifest", help="CSV with field,obs,file and optional sha256")
    c.add_argument("--images", help="Local ACIS center image directory")
    c.add_argument("--since", help="Public date YYYY-MM-DD inclusive")
    c.add_argument("--until", help="Public date YYYY-MM-DD exclusive")
    c.add_argument("--download", action="store_true", help="Enable online archive retrieval")
    c.add_argument("--catalog-check", action="store_true", help="Enable online catalog screening")
    c.add_argument("--spectra", help="Local spectroscopic comparison CSV")
    a = p.parse_args(argv)

    try:
        if a.cmd == "catalogs":
            _print(
                {
                    k: {"service": v.service, "table": v.table, "band": v.band, "note": v.note}
                    for k, v in CATALOGS.items()
                }
            )
        elif a.cmd == "columns":
            _print(_tab(tap.columns(get(a.catalog)), 500))
        elif a.cmd == "cone":
            t = tap.cone(get(a.catalog), a.ra, a.dec, a.radius)
            _print({"n": len(t), "rows": _tab(t, a.max)})
        elif a.cmd == "adql":
            t = tap.run(get(a.catalog).service, a.query)
            _print({"n": len(t), "rows": _tab(t, 200)})
        elif a.cmd == "known":
            checks = xmatch.known_check(a.ra, a.dec, a.err)
            _print(checks)
            return 2 if any(d["status"] != "ok" for d in checks.values()) else 0
        elif a.cmd == "verify":
            _print(evidence.verify(a.directory))
        elif a.cmd == "hardness":
            _print(controls.hardness(a.soft, a.hard, a.off_soft, a.off_hard, a.alpha))
        elif a.cmd == "stellar":
            _print(controls.stellar_comparison(a.z, a.mass, a.sfr, a.luminosity))
        elif a.cmd == "hunt":
            if a.strategy == "fermi-unassoc":
                from .strategies import fermi_unassoc as s

                result = s.run_all(
                    outdir=a.out or "xrayhunt_runs/fermi_unassoc",
                    limit=a.limit,
                    catalogs=a.catalogs.split(","),
                    min_abs_b=a.min_abs_b,
                    max_semimajor_deg=a.max_semimajor,
                    offset=a.offset,
                    seed=a.seed,
                    replay_tap=a.replay_tap,
                )
            else:
                from .strategies import chandra_recurrent_agn as chandra

                result = chandra.run_all(
                    outdir=a.out or "xrayhunt_runs/chandra",
                    manifest=a.manifest,
                    images=a.images,
                    limit=a.limit,
                    offset=a.offset,
                    since=a.since,
                    until=a.until,
                    download=a.download,
                    catalog_check=a.catalog_check,
                    spectra=a.spectra,
                    seed=a.seed,
                    replay_tap=a.replay_tap,
                )
            _print(result)
            return 2 if result["n_lookup_errors"] else 0
    except (ValueError, OSError, KeyError) as e:
        _print({"error": "invalid_input_or_io", "detail": str(e)})
        return 2
    except tap.LookupFailed as e:
        _print({"error": "lookup_failed", "detail": str(e)})
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
