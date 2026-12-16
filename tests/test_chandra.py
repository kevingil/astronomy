import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from xrayhunt import chandra_archive as archive
from xrayhunt import evidence, tap
from xrayhunt.controls import stellar_comparison
from xrayhunt.strategies import chandra_recurrent_agn as c


def image(path, obs, count, shift=0):
    data = np.zeros((192, 192), dtype=np.int16)
    data[95, 95 + shift] = count
    data[5, 10] = 100
    if obs >= 3:
        data[140, 140] = 100  # Appears only in validation
    w = WCS(naxis=2)
    w.wcs.crpix = [96 + shift, 96]
    w.wcs.crval = [359.999, 30.0]
    w.wcs.cdelt = [-0.492 / 3600, 0.492 / 3600]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    h = w.to_header()
    h.update(
        {
            "DATE-OBS": f"2025-01-0{obs}",
            "OBS_ID": obs,
            "EXPOSURE": 100.0,
            "DSTYP1": "energy",
            "DSVAL1": "500:7000",
            "INSTRUME": "ACIS",
            "TELESCOP": "CHANDRA",
        }
    )
    fits.writeto(path, data, h, overwrite=True)


class ChandraTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.manifest = self.base / "manifest.csv"
        self.out = self.base / "out"
        self.manifest.write_text(
            "field,obs,file\n" + "".join(f"A,{i},{i}.fits\n" for i in (5, 2, 1, 4, 3))
        )
        for i, n in enumerate([10, 8, 0, 7, 12], 1):
            image(self.base / f"{i}.fits", i, n, i)
        self.kw = {"outdir": self.out, "images": self.base, "manifest": self.manifest}

    def test_recovery(self):
        spectra = self.base / "spec.csv"
        spectra.write_text("specobjid,ra,dec,class,z\n17,359.999,30,GALAXY,0.5\n")
        with patch("requests.sessions.Session.request", side_effect=AssertionError("offline")):
            result = c.run_all(**self.kw, spectra=spectra)
        self.assertEqual(result["n_trials"], 1)
        peaks = json.loads((self.out / "recurrent.json").read_text())
        self.assertEqual(len(peaks), 1)
        p = peaks[0]
        self.assertEqual(p["status"], "unchecked")
        self.assertEqual([v["on"] for v in p["visits"]], [10, 8, 0, 7, 12])
        self.assertEqual(p["repeated_visits"], 2)
        self.assertEqual(p["spectra"][0]["specobjid"], "17")
        self.assertEqual(p["shifted_galaxy_mean"], 0)
        self.assertFalse(evidence.verify(self.out)["failed"])
        with self.assertRaises(ValueError):
            c.run_all(**self.kw)
        image(self.base / "5.fits", 5, 22)
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            c.run_all(self.base / "recheck", self.out / "visits.csv", self.base)

    def test_single_flare(self):
        image(self.base / "4.fits", 4, 0)
        self.assertEqual(c.run_all(**self.kw)["n_recurrent"], 0)

    def test_bad_visit(self):
        image(self.base / "5.fits", 1, 12)
        with self.assertRaises(ValueError):
            c.run_all(**self.kw)
        self.assertTrue(evidence.verify(self.out)["failed"])

    def test_duplicate(self):
        with self.manifest.open("a") as f:
            f.write("B,2,2.fits\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            c.run_all(**self.kw)

    def test_archive_plan_and_download(self):
        rows = Table({"obsid": [1, 2, 3, 4], "ra": [359.999, 0, 15, 0.001], "dec": [20] * 4})
        with patch.object(tap, "run", return_value=rows):
            fields = archive.fields(None, "2024-01-01", "2025-01-01", 0, 1)
        self.assertEqual([x["obs"] for x in fields[0]], ["1", "2", "4"])
        with evidence.run(self.out), patch.object(archive.requests, "get") as get:
            get.return_value.text = '<a href="acisf00001N002_cntr_img2.fits.gz">'
            get.return_value.content = b"abc"
            path, r = archive.fetch(fields[0][0], None, True)
            self.assertEqual(path.read_bytes(), b"abc")
            self.assertTrue(r["url"].endswith("/1/1/primary/acisf00001N002_cntr_img2.fits.gz"))

    def test_failed_screen(self):
        with patch.object(tap, "cone", side_effect=tap.LookupFailed("timeout")):
            result = c.run_all(**self.kw, catalog_check=True)
        self.assertEqual(result["n_lookup_errors"], 4)
        self.assertEqual(result["n_no_catalog_match"], 0)
        self.assertEqual(
            json.loads((self.out / "recurrent.json").read_text())[0]["status"], "incomplete"
        )

    def test_stellar(self):
        self.assertAlmostEqual(
            stellar_comparison(0, 1e10, 0, 10**39.37)["observed_over_expected"], 1
        )
        with self.assertRaises(ValueError):
            stellar_comparison(0.1, 1, -1, 3)

    def test_hardness(self):
        from xrayhunt.controls import hardness

        self.assertAlmostEqual(hardness(4, 10, 2, 2, 0.5)["hardness"], 0.5)
        self.assertIsNone(hardness(1, 10, 3, 2, 0.5)["hardness"])
        with self.assertRaises(ValueError):
            hardness(4, 10, 2, 2, -1)

    def test_cli(self):
        from contextlib import redirect_stdout
        from io import StringIO

        from xrayhunt.cli import main

        capture = StringIO()
        with redirect_stdout(capture):
            result = main(
                [
                    "hunt",
                    "chandra-recurrent-agn",
                    "--manifest",
                    str(self.manifest),
                    "--images",
                    str(self.base),
                    "--out",
                    str(self.out),
                ]
            )
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(capture.getvalue())["n_recurrent"], 1)
