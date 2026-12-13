"""xrayhunt CLI. Every command prints JSON to stdout so agents can parse it."""
from __future__ import annotations
import argparse, json, sys
from . import tap, xmatch
from .registry import CATALOGS, get


def _print(obj):
    json.dump(obj, sys.stdout, indent=1, default=str); print()


def _tab(t, n):
    return [dict(zip(t.colnames, [str(v) for v in row])) for row in t[:n]]


def main(argv=None):
    p = argparse.ArgumentParser(prog="xrayhunt")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("catalogs", help="list registered catalogs")
    c = sub.add_parser("columns", help="list a catalog's columns from TAP_SCHEMA"); c.add_argument("catalog")
    c = sub.add_parser("cone", help="cone search one catalog")
    c.add_argument("catalog"); c.add_argument("ra", type=float); c.add_argument("dec", type=float)
    c.add_argument("--radius", type=float, default=30, help="arcsec"); c.add_argument("--max", type=int, default=50)
    c = sub.add_parser("adql", help="raw ADQL against a catalog's service")
    c.add_argument("catalog"); c.add_argument("query")
    c = sub.add_parser("known", help="SIMBAD+Gaia+ATNF known-object check at a position")
    c.add_argument("ra", type=float); c.add_argument("dec", type=float); c.add_argument("--err", type=float, default=2.0)
    c = sub.add_parser("hunt", help="run a strategy end to end")
    c.add_argument("strategy", choices=["fermi-unassoc"]); c.add_argument("--limit", type=int)
    c.add_argument("--min-abs-b", type=float, default=10); c.add_argument("--max-semimajor", type=float, default=0.08)
    c.add_argument("--catalogs", default="4xmm,csc,2sxps,erass1"); c.add_argument("--out", default=None)
    a = p.parse_args(argv)

    try:
        if a.cmd == "catalogs":
            _print({k: {"service": v.service, "table": v.table, "band": v.band, "note": v.note} for k, v in CATALOGS.items()})
        elif a.cmd == "columns":
            _print(_tab(tap.columns(get(a.catalog)), 500))
        elif a.cmd == "cone":
            t = tap.cone(get(a.catalog), a.ra, a.dec, a.radius); _print({"n": len(t), "rows": _tab(t, a.max)})
        elif a.cmd == "adql":
            t = tap.run(get(a.catalog).service, a.query); _print({"n": len(t), "rows": _tab(t, 200)})
        elif a.cmd == "known":
            _print(xmatch.known_check(a.ra, a.dec, a.err))
        elif a.cmd == "hunt":
            from .strategies import fermi_unassoc as s
            _print(s.run_all(outdir=a.out or "xrayhunt_runs/fermi_unassoc", limit=a.limit,
                             catalogs=a.catalogs.split(","), min_abs_b=a.min_abs_b, max_semimajor_deg=a.max_semimajor))
    except tap.LookupFailed as e:
        _print({"error": "lookup_failed", "detail": str(e)}); return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
