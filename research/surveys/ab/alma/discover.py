"""Retrieve public image metadata for two CONDOR pointings."""

import csv
from pathlib import Path

import requests

root = Path(__file__).resolve().parents[3]
cache = root / "xrayhunt_runs/ab/alma"
cache.mkdir(parents=True, exist_ok=True)


def read(name):
    with Path(name + ".csv").open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    if not rows:
        raise ValueError(f"No results for {name}")
    with Path(name + ".csv").open("w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def tap():
    q = """SELECT proposal_id,obs_id,target_name,s_ra,s_dec,s_fov,frequency,
              member_ous_uid,t_exptime,t_min,t_max,obs_release_date,qa2_passed
      FROM ivoa.obscore WHERE proposal_id='2024.1.00100.L'
      AND target_name IN ('UDS16442','UDS28473') AND obs_release_date<'2026-12-17'
      AND dataproduct_type='cube' AND science_observation='T'"""
    r = requests.get(
        "https://almascience.eso.org/tap/sync",
        params=dict(REQUEST="doQuery", LANG="ADQL", QUERY=q, FORMAT="csv"),
        timeout=30,
    )
    r.raise_for_status()
    rows = list(csv.DictReader(r.text.splitlines()))
    assert len(rows) == 8 and all(t["qa2_passed"] == "T" for t in rows)
    save("alma", rows)


if __name__ == "__main__":
    tap()
