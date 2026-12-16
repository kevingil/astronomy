"""Screen ACIS center images for recurring sources before looking at host positions."""

import csv
import warnings
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
from scipy.stats import binom

from .. import chandra_archive, evidence, tap
from ..controls import shifted
from ..registry import get

RADIUS = 3
INNER, OUTER = 8, 14
AREA = RADIUS**2 / (OUTER**2 - INNER**2)
CATALOGS = {"csc": 8, "4xmm": 10, "2sxps": 15, "erass1": 25}


def load(path, obs):
    data, h = fits.getdata(path, header=True)
    if data.ndim != 2 or max(data.shape) > 2048:
        raise ValueError("Expected ACIS center image")
    bands = [h.get(f"DSVAL{i}") for i in range(1, 50) if h.get(f"DSTYP{i}", "").lower() == "energy"]
    if (
        h["TELESCOP"] != "CHANDRA"
        or h["INSTRUME"] != "ACIS"
        or int(h["OBS_ID"]) != int(obs)
        or bands != ["500:7000"]
        or data.dtype.kind not in "ui"
        or data.min() < 0
        or not 0 < float(h["EXPOSURE"]) < np.inf
    ):
        raise ValueError(f"Invalid 0.5–7 keV ACIS counts image for {obs}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        w = WCS(h, naxis=2)
    if not w.has_celestial or not np.allclose(
        [s.to_value(u.arcsec) for s in w.proj_plane_pixel_scales()], 0.492, atol=0.001
    ):
        raise ValueError(f"Unexpected ACIS WCS for {obs}")
    y, x = np.nonzero(data)
    return {
        "obs": obs,
        "date": h["DATE-OBS"],
        "exposure": float(h["EXPOSURE"]),
        "sky": w.pixel_to_world(x, y),
        "counts": data[y, x].astype(np.int64),
        "wcs": w,
        "shape": data.shape,
    }


def discover(visits):
    """Use only early visits. Search a 1 arcsec grid, then refine by count centroid."""
    h, w = visits[0]["shape"]
    center = visits[0]["wcs"].pixel_to_world((w - 1) / 2, (h - 1) / 2)
    frame = center.skyoffset_frame()
    coords = [v["sky"].transform_to(frame) for v in visits]
    xy = np.vstack([np.column_stack((c.lon.arcsec, c.lat.arcsec)) for c in coords])
    weights = np.concatenate([v["counts"] for v in visits])
    tree = cKDTree(xy)
    extent = int(np.ceil(np.hypot(w, h) * 0.492 / 2))
    y, x = np.mgrid[-extent : extent + 1, -extent : extent + 1]
    grid = np.column_stack((x.ravel(), y.ravel()))
    # Scatter each occupied pixel to the grid points in its aperture.
    totals = np.zeros(len(grid))
    grid_tree = cKDTree(grid)
    for start in range(0, len(weights), 32768):
        chunk = cKDTree(xy[start : start + 32768])
        hits = grid_tree.sparse_distance_matrix(chunk, RADIUS, output_type="coo_matrix")
        totals += np.bincount(hits.row, weights=weights[start + hits.col], minlength=len(grid))
    totals = totals.reshape(x.shape)
    maxima = (totals >= 10) & (totals == maximum_filter(totals, size=7))
    peaks = []
    for i, j in sorted(zip(*np.nonzero(maxima)), key=lambda ij: -totals[ij]):
        seed = np.array([x[i, j], y[i, j]])
        ids = tree.query_ball_point(seed, RADIUS)
        pos = np.average(xy[ids], axis=0, weights=weights[ids])
        if all(np.linalg.norm(pos - p) > 5 for p in peaks):
            p = SkyCoord(*pos, unit="arcsec", frame=frame).icrs
            if any(covered(v, p) for v in visits):
                peaks.append(pos)
    return [SkyCoord(*pos, unit="arcsec", frame=frame).icrs for pos in peaks]


def covered(v, p):
    x, y = v["wcs"].world_to_pixel(p)
    height, width = v["shape"]
    margin = (OUTER + 1) / 0.492
    return (x >= margin) & (y >= margin) & (x < width - margin) & (y < height - margin)


def measure(v, positions, phase):
    if not positions:
        return []
    p = SkyCoord(positions)
    inside = covered(v, p)
    result = [
        {
            "obs": v["obs"],
            "date": v["date"],
            "exposure": v["exposure"],
            "phase": phase,
            "covered": bool(ok),
            "on": 0 if ok else None,
            "off": 0 if ok else None,
        }
        for ok in inside
    ]
    if len(v["sky"]):
        i, j, d, _ = v["sky"].search_around_sky(p, OUTER * u.arcsec)
        for k, count, r in zip(i, v["counts"][j], d.arcsec):
            if inside[k] and (r <= RADIUS or r > INNER):
                result[k]["on" if r <= RADIUS else "off"] += int(count)
    return result


def detect(field, visits):
    visits = sorted(visits, key=lambda v: v["date"])
    split = len(visits) // 2
    positions = discover(visits[:split])
    stats = [
        measure(v, positions, "discovery" if i < split else "validation")
        for i, v in enumerate(visits)
    ]
    rows = []
    for idx, p in enumerate(positions):
        epochs = [s[idx] for s in stats]
        early = [s for s in epochs[:split] if s["covered"]]
        late = [s for s in epochs[split:] if s["covered"]]
        on = sum(s["on"] for s in late)
        off = sum(s["off"] for s in late)
        repeated = sum(s["on"] >= 4 and s["on"] > s["off"] * AREA for s in late)
        prob = float(binom.sf(on - 1, on + off, AREA / (1 + AREA)))
        rows.append(
            {
                "field": field,
                "id": idx + 1,
                "ra": float(p.ra.deg),
                "dec": float(p.dec.deg),
                "visits": epochs,
                "discovery_on": sum(s["on"] for s in early),
                "validation_on": on,
                "validation_off": off,
                "validation_background": off * AREA,
                "repeated_visits": repeated,
                "local_p": prob,
            }
        )
    return rows


def screen(peak):
    checks = {}
    for key, radius in CATALOGS.items():
        cat = get(key)
        try:
            rows = tap.cone(cat, peak["ra"], peak["dec"], radius)
            checks[key] = {
                "status": "ok",
                "names": [str(n) for n in rows[cat.name]],
                "radius": radius,
            }
        except tap.LookupFailed as e:
            checks[key] = {"status": "error", "error": str(e), "radius": radius}
    return checks


def hosts(path):
    """Read a local spectroscopic comparison sample with unique spectrum IDs."""
    with Path(path).open(newline="") as f:
        data = list(csv.DictReader(f))
    if (
        not data
        or any(not r["specobjid"] or not r["class"] for r in data)
        or len({r["specobjid"] for r in data}) != len(data)
    ):
        raise ValueError("Need a nonempty comparison table with distinct specobjid")
    sky = SkyCoord([float(r["ra"]) for r in data], [float(r["dec"]) for r in data], unit="deg")
    if not np.isfinite(sky.ra.deg).all() or not np.isfinite(sky.dec.deg).all():
        raise ValueError("Invalid spectrum position")
    return sky, data


def associate(row, sample, seed):
    pos = SkyCoord(row["ra"], row["dec"], unit="deg")
    sky, data = sample
    d = pos.separation(sky).arcsec
    nearby = np.where(d <= 56)[0]
    offsets = shifted(row["ra"], row["dec"], 15, 55, seed, size=8192)
    matches = []
    expected = 0
    for i in nearby:
        galaxy = data[i]["class"].strip().upper() == "GALAXY"
        if galaxy:
            expected += float(np.mean(offsets.separation(sky[i]).arcsec <= 1))
        if d[i] <= 1:
            matches.append(dict(data[i], separation_arcsec=float(d[i])))
    row.update(spectra=matches, shifted_galaxy_mean=expected)


def run_all(
    outdir="xrayhunt_runs/chandra",
    manifest=None,
    images=None,
    limit=None,
    offset=0,
    since=None,
    until=None,
    download=False,
    catalog_check=False,
    spectra=None,
    seed=0,
    replay_tap=None,
):
    if replay_tap and (download or not catalog_check):
        raise ValueError("TAP replay requires local images and catalog checks")
    if seed < 0 or bool(download) == bool(images) or (not manifest and not download):
        raise ValueError(
            "Choose local images with a manifest or explicit download, and a nonnegative seed"
        )
    config = {
        "strategy": "chandra-recurrent-agn",
        "manifest": manifest,
        "images": images,
        "limit": limit,
        "offset": offset,
        "since": since,
        "until": until,
        "download": download,
        "catalog_check": catalog_check,
        "spectra": spectra,
        "seed": seed,
        "replay_tap": replay_tap,
    }
    if manifest:
        config["manifest_sha256"] = evidence.sha256(manifest)
    if spectra:
        config["spectra_sha256"] = evidence.sha256(spectra)
    with evidence.run(outdir, **config) as out:
        fields = chandra_archive.fields(manifest, since, until, offset, limit)
        peaks = []
        with (out / "visits.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["field", "obs", "file", "sha256", "url"])
            writer.writeheader()
            for field in fields:
                visits = []
                for row in field:
                    path, record = chandra_archive.fetch(row, images, download)
                    writer.writerow(record)
                    visits.append(load(path, row["obs"]))
                peaks.extend(detect(field[0]["field"], visits))
        for p in peaks:
            p["adjusted_p"] = min(1.0, p["local_p"] * len(peaks))
            p["repeat"] = (
                p["discovery_on"] >= 10 and p["repeated_visits"] >= 2 and p["adjusted_p"] < 0.001
            )
        evidence.write(out / "peaks.json", peaks)
        if spectra:
            (out / "spectra.csv").write_bytes(Path(spectra).read_bytes())
        sample = hosts(out / "spectra.csv") if spectra else None
        repeats = [p for p in peaks if p["repeat"]]
        for i, p in enumerate(repeats):
            checks = screen(p) if catalog_check else {}
            p["checks"] = checks
            if not checks:
                p["status"] = "unchecked"
            elif any(c["status"] != "ok" for c in checks.values()):
                p["status"] = "incomplete"
            elif any(c["names"] for c in checks.values()):
                p["status"] = "catalog_neighbor"
            else:
                p["status"] = "no_catalog_match"
            if sample:
                associate(p, sample, seed + i)
        evidence.write(out / "recurrent.json", repeats)
        summary = {
            "n_fields": len(fields),
            "n_trials": len(peaks),
            "n_recurrent": len(repeats),
            "n_lookup_errors": sum(
                c["status"] != "ok" for p in repeats for c in p["checks"].values()
            ),
            "n_no_catalog_match": sum(p["status"] == "no_catalog_match" for p in repeats),
        }
        if sample:
            summary["n_galaxy_matches"] = sum(
                s["class"].strip().upper() == "GALAXY" for p in repeats for s in p["spectra"]
            )
            summary["expected_galaxy_matches"] = sum(p["shifted_galaxy_mean"] for p in repeats)
        evidence.write(out / "summary.json", summary)
        return summary
