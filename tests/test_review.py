import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from astropy.table import Table
from xrayhunt import tap, xmatch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills/finding-review/scripts"
DATA = ROOT / "research/surveys/review"


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


build = module(DATA / "build.py")
catalogs = module(SCRIPTS / "catalogs.py")
with patch.dict(sys.modules, catalogs=catalogs):
    vizier = module(SCRIPTS / "vizier.py")


class ReviewTests(unittest.TestCase):
    def test_skydex_screen_is_independent(self):
        screen = module(ROOT / "research/surveys/skydex/check.py")
        rows = screen.review()
        selected = [r for r in rows if r["decision"] == "prepare"]
        self.assertEqual(len(rows), 50)
        self.assertEqual([r["name"] for r in selected], ["SPT 242"])
        self.assertEqual({r["report"] for r in selected}, {"spt0411-euclid-pair"})
        self.assertEqual(sum(r["stage"] == "Shelved" for r in selected), 0)
        self.assertTrue(any(r["stage"] == "Known" for r in selected))
        self.assertEqual(sum(r["decision"] == "decline" for r in rows), 5)
        ledger = build.read(DATA / "ledger.csv")
        queue = build.read(ROOT / "findings/queue.csv")
        self.assertEqual({r["queued_as"] for r in selected}, {r["report"] for r in selected})
        self.assertTrue(all(r["queued_as"] == r["report"] for r in rows))
        for invalid in [[dict(rows[0], report="other")] + rows[1:], rows[1:], rows + rows[:1], [dict(rows[0], name="ACT 200")] + rows[1:],
                        [dict(r, report="") if r["decision"] == "prepare" else r for r in rows]]:
            with self.assertRaises(ValueError):
                list(screen.reconcile(ledger, queue, invalid))

    def test_cohort(self):
        rows = list(build.build())
        self.assertEqual(len(rows), 54)
        self.assertEqual(sum(r["disposition"] == "research" for r in rows), 53)
        self.assertEqual(len(set(r["report_id"] for r in rows if r["report_id"])), 1)
        self.assertEqual(sum(bool(r["Xray_18arcsec"]) for r in rows), 19)
        self.assertEqual(sum(r["SIMBAD"] == "match" for r in rows), 21)
        self.assertEqual(sum(r["VizieR_GaiaDR3"] == "match" for r in rows), 15)
        for r, stored in zip(rows, build.read(DATA / "ledger.csv"), strict=True):
            self.assertEqual({k: str(v) for k, v in r.items()}, stored)
            self.assertEqual(r["ESA_GaiaDR3_count"], r["VizieR_GaiaDR3_count"])
            self.assertTrue(r["reason"] and r["next_test"] and (ROOT / r["evidence"]).is_file())

    def test_optical_pair(self):
        import hashlib
        items = build.read(ROOT / "findings/queue.csv")
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertEqual(item["positions"], "SPT 242")
        report = ROOT / item["report"]
        self.assertEqual(hashlib.sha256(report.read_bytes()).hexdigest(), item["sha256"])
        folder = report.parent / "code" / item["id"]
        blocks = build.read(folder / "inputs.csv")
        self.assertEqual(len(blocks), 16)
        self.assertEqual(len({x["block"] for x in blocks}), 4)
        self.assertEqual(len({s for x in blocks for s in x["raw"].split()}), 8)
        self.assertEqual([r["NUMBER"] for r in build.read(folder / "optical.csv")], ["3648", "3647"])
        for script in ("verify.py", "controls.py"):
            run = subprocess.run([sys.executable, "-B", str(folder / script)],
                                 check=True, capture_output=True, text=True, timeout=45)
            if script == "verify.py":
                lines = [line.split() for line in run.stdout.splitlines() if line[:1].isdigit()]
                self.assertEqual(len(lines), 20)
                self.assertAlmostEqual(max(float(r[3]) for r in lines), 0.4741, places=4)
                z = [float(r[4]) for r in lines if r[1] != "OII"]
                self.assertEqual(len(z), 16)
                self.assertAlmostEqual(sum(z) / len(z), 0.3204645, places=6)
            else:
                self.assertEqual(run.stdout.splitlines()[-2:], ["[[40  0]", " [ 0 40]]"])

    def test_archived_packages(self):
        import hashlib
        archived = build.read(ROOT / "research/surveys/assessment/packages.csv")
        self.assertEqual(len(archived), 15)
        self.assertEqual({r["id"] for r in archived},
                         {r["report"] for r in build.read(ROOT / "research/surveys/assessment/retired.csv")})
        for item in archived:
            self.assertEqual(item["status"], "retired")
            self.assertTrue(item["report"].startswith("research/"))
            self.assertEqual(hashlib.sha256((ROOT / item["report"]).read_bytes()).hexdigest(), item["sha256"])
            report = ROOT / item["report"]
            folder = report.parent / "code" / item["id"]
            if item["id"] in {"muse-act0414-200", "muse-spt0411-inner", "jwst-j0454-sw"}:
                continue
            self.assertIn("reported_to: not yet", report.read_text())
            members = [r["name"] for r in build.read(folder / "positions.csv")]
            self.assertEqual(members, item["positions"].split("|"))
            for row in build.read(folder / "manifest.csv"):
                data = (folder / row["file"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"])
            subprocess.run([sys.executable, "-B", str(folder / "verify.py")],
                           check=True, capture_output=True, timeout=10)

    def test_closed_followups(self):
        ten = DATA / "ten"
        cases = {r["name"] for r in build.build() if r["stage"] == "Shelved"}
        self.assertEqual(len(cases), 10)
        self.assertEqual(cases, {r["name"] for r in build.read(ten / "archives.csv")})
        self.assertFalse(any(r["stage"] == "Reopen" for r in build.build()))
        events = build.read(ten / "events.csv")
        self.assertEqual(len({r["obs"] for r in events}), 22)
        self.assertEqual(sum(r["original_sha_match"] == "True" for r in events), 12)
        for r in build.read(ten / "xsummary.csv"):
            if r["part"] == "all":
                for field in ("on", "off", "after_edge"):
                    self.assertEqual(int(r[field]), sum(int(t[field]) for t in events if t["name"] == r["name"]))
        self.assertEqual(len(build.read(ten / "alignment.csv")), 22)
        self.assertEqual(len({r["file"] for r in build.read(ten / "g141.csv")}), 8)
        passing = [r["predicted_A"] for r in build.read(ten / "registered_line_tests.csv")
                   if r["model"] != "anchor" and r["passed"] == "True"]
        self.assertEqual(passing, ["5578.28"])
        self.assertTrue(all(r["identical_pixels"] == "True" for r in build.read(ten / "cutouts.csv")))

    def test_report_changed(self):
        with patch.object(Path, "read_bytes", return_value=b"modified"):
            with self.assertRaises(ValueError):
                build.reports()

    def test_parsers(self):
        header = b"main_id,ra,dec,rvz_redshift\n"
        target = {"ra": "10", "dec": "-1"}
        self.assertEqual(catalogs.parse_simbad(header, target), [])
        for raw in (b"", b"<html>", header + b"wrong,10,-3,\n", header+b"truncated,10"):
            with self.assertRaises(ValueError):
                catalogs.parse_simbad(raw, target)
        schema = (b"#INFO\tservice_protocol=ASU\n#Name: I/355/gaiadr3\n"
                  b"#Column\tSource\t(I19)\n#Column\tDEJ2000\t(F15.11)\t[ucd=pos.eq.dec]\n")
        self.assertEqual(vizier.parse_vizier(schema, target), [])
        for raw in (schema[:-5], schema + b"#INFO\tError=timeout\n", b"<html>"):
            with self.assertRaises(ValueError):
                vizier.parse_vizier(raw, target)

    def test_mirrors(self):
        with patch.object(tap, "run", return_value=Table()) as run:
            self.assertEqual(xmatch.simbad(1, 2, 3)[1], "ok")
            self.assertEqual(run.call_count, 1)
        with patch.object(tap, "run", side_effect=[tap.LookupFailed("down"), Table()]) as run:
            self.assertEqual(xmatch.simbad(1, 2, 3)[1], "ok")
            self.assertEqual(run.call_count, 2)
        with patch.object(tap, "run", side_effect=tap.LookupFailed("down")):
            self.assertIn("error", xmatch.simbad(1, 2, 3)[1])

    def test_coordination(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            cmd = [sys.executable, "-B", str(SCRIPTS / "review.py"),
                   "--ledger", str(DATA / "ledger.csv"), "--state", str(path / "db")]

            def call(*args):
                return json.loads(subprocess.check_output(cmd + list(args)))

            self.assertEqual(call("status")["research_groups"], {"deferred": 49})
            self.assertNotIn("token", call("claim", "--worker", "automatic"))
            workers = [subprocess.Popen(cmd+["claim", "--worker", worker, "--group", "DESI pair 2"],
                                        stdout=subprocess.PIPE) for worker in ["a", "b"]]
            results = [json.loads(proc.communicate(timeout=10)[0]) for proc in workers]
            self.assertEqual(sum("token" in r for r in results), 1)
            idx = next(i for i,r in enumerate(results) if "token" in r)
            self.assertEqual(len(results[idx]["positions"]), 2)
            evidence = path / "note"
            evidence.write_text("Missing spectrum")
            finish = ["finish", "--token", results[idx]["token"], "--evidence", str(evidence),
                      "--outcome", "blocked", "--worker"]
            self.assertNotEqual(subprocess.run(cmd+finish+["ab"[1-idx]], capture_output=True).returncode, 0)
            call(*finish, "ab"[idx])
            self.assertNotIn("token", call("claim", "--worker", "c", "--group", "DESI pair 2"))
            call("retry", "--group", "DESI pair 2")
            self.assertIn("token", call("claim", "--worker", "c", "--group", "DESI pair 2"))
            import sqlite3
            with sqlite3.connect(path/"db") as db:
                db.execute("UPDATE jobs SET expires=0")
            self.assertIn("token", call("claim", "--worker", "d", "--group", "DESI pair 2"))
