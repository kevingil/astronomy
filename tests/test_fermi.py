import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from astropy.table import Table

from xrayhunt import evidence, tap, xmatch
from xrayhunt.geometry import in_ellipse
from xrayhunt.strategies import fermi_unassoc as f


def targets():
    return Table(
        rows=[
            {
                "name": "A",
                "ra": 359.999,
                "dec": 60.0,
                "semi_major_axis_95": 0.01,
                "semi_minor_axis_95": 0.005,
                "position_angle_95": 90.0,
            }
        ]
    )


def cone(cat, *args):
    return Table(
        rows=[
            {
                cat.name: cat.key,
                cat.ra: 0.001,
                cat.dec: 60.0,
                cat.poserr: 1.0,
                **{k: 1 for k in cat.extra},
            }
        ]
    )


class FermiTest(TestCase):
    def test_ellipse_seam(self):
        inside, d = in_ellipse(359.999, 60, 0.01, 0.005, 90, [0.001, 0.001], [60, 60.01])
        self.assertEqual(inside.tolist(), [True, False])
        self.assertAlmostEqual(d[0], 0.1, places=5)

    def test_shifts(self):
        points = Table({"name": ["A", "B", "C"], "ra": [0.001, 0.029, 0.049], "dec": [60.0] * 3})
        with patch.object(tap, "cone", return_value=points):
            x, s = f.xsearch(targets(), ["csc"])
            self.assertEqual(s, f.xsearch(targets(), ["csc"])[1])
        self.assertEqual(len(x), 1)
        self.assertEqual(s[0]["n_annulus"], 1)
        self.assertGreater(s[0]["shifted_mean"], 0)

    def test_per_field_errors(self):
        for failure in ["psrcat", "gaia", "simbad", "csc", None]:

            def search(cat, *args, failure=failure):
                if cat.key == failure:
                    raise tap.LookupFailed("timeout")
                return cone(cat) if cat.band == "x-ray" else Table()

            with (
                self.subTest(failure=failure),
                TemporaryDirectory() as d,
                patch.object(f, "select", return_value=targets()),
                patch.object(tap, "cone", side_effect=search),
                patch.object(
                    xmatch,
                    "simbad",
                    return_value=(Table(), "error" if failure == "simbad" else "ok"),
                ),
            ):
                summary = f.run_all(d, catalogs=["csc", "4xmm"])
                groups = json.loads((Path(d) / "candidates.json").read_text())
                self.assertEqual(len(groups), 1)
                self.assertEqual(len(groups[0]["detections"]), 1 if failure == "csc" else 2)
                self.assertEqual(
                    summary["n_lookup_errors"], 0 if not failure else len(groups[0]["detections"])
                )
                self.assertEqual(summary["n_candidates_no_simbad"], int(not failure))
                self.assertEqual(summary["n_xray_in_ellipse"], 0 if failure else 2)
                self.assertEqual(summary["retry_fields"], ["A"] if failure else [])
                self.assertEqual(groups[0]["score"] is None, bool(failure))
                self.assertFalse(evidence.verify(d)["failed"])

    def test_chains_and_same_catalog(self):
        rows = [
            {"fermi": "A", "ra": i / 3600, "dec": 0, "poserr_arcsec": 1, "catalog": k, "xname": k}
            for i, k in enumerate(["a", "b", "c", "c"])
        ]
        groups = f.groups(rows)
        self.assertEqual(sorted(map(len, groups)), [1, 1, 2])

    def test_empty_and_overflow(self):
        with (
            TemporaryDirectory() as d,
            patch.object(f, "select", return_value=targets()),
            patch.object(tap, "cone", return_value=Table()),
        ):
            self.assertEqual(f.run_all(d)["n_groups"], 0)
        for status in ("OVERFLOW", "OK", "ERROR"):
            xml = f"""<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
            <RESOURCE type="results"><INFO name="QUERY_STATUS" value="OK"/>
            <TABLE><FIELD name="ra" datatype="double"/><DATA><TABLEDATA></TABLEDATA></DATA></TABLE>
            <INFO name="QUERY_STATUS" value="{status}"/></RESOURCE></VOTABLE>"""
            with (
                TemporaryDirectory() as d,
                patch.object(tap, "LOG", Path(d) / "history"),
                patch.object(tap.requests, "post") as req,
            ):
                req.return_value.content = xml.encode()
                with evidence.run(Path(d) / "out") as dest:
                    if status == "OK":
                        self.assertEqual(len(tap.run("url", "query", retries=0)), 0)
                    else:
                        with self.assertRaises(tap.LookupFailed):
                            tap.run("url", "query", retries=0)
                rec = json.loads((dest / "queries.jsonl").read_text())
                self.assertEqual(rec["ok"], status == "OK")
                self.assertEqual((dest / rec["file"]).read_text(), xml)
                evidence.verify(dest)
                (dest / rec["file"]).write_text("")
                with self.assertRaises(ValueError):
                    evidence.verify(dest)

    def test_selection(self):
        with patch.object(tap, "run", return_value=Table({"name": ["A", "B", "C"]})) as query:
            self.assertEqual(f.select(offset=1, limit=1)["name"].tolist(), ["B"])
            sql = query.call_args.args[1]
            self.assertIn("27.69", sql)
            self.assertIn("assoc_name IS NULL", sql)

    def test_exact_replay_never_calls_archive(self):
        xml = b"""<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
        <RESOURCE type="results"><INFO name="QUERY_STATUS" value="OK"/>
        <TABLE><FIELD name="ra" datatype="double"/><DATA><TABLEDATA>
        <TR><TD>42</TD></TR></TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>"""
        with (
            TemporaryDirectory() as d,
            patch.object(tap, "LOG", Path(d) / "log"),
            patch.object(tap.requests, "post") as req,
        ):
            req.return_value.content = xml
            with evidence.run(Path(d) / "first") as first:
                self.assertEqual(tap.run("url", "Q")["ra"][0], 42)
            with evidence.run(Path(d) / "second", replay_tap=first):
                self.assertEqual(tap.run("url", "Q")["ra"][0], 42)
                with self.assertRaisesRegex(tap.LookupFailed, "Missing exact query"):
                    tap.run("url", "other")
            self.assertEqual(req.call_count, 1)
