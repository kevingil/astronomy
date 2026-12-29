"""Count words in published primary finding headers. Requires gh, requests and PyYAML."""

import csv
import hashlib
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import yaml

patterns = {
    "moving": r"asteroid|solar.system|trans.neptun|minor planet|centaur|comet|trojan|near.earth",
    "lens": r"gravitational.lens|strong.lens|lensed|lensing|einstein ring|arcs? (?:around|behind)",
    "muse": r"\bMUSE\b",
    "alma": r"\bALMA\b",
    "planetary_nebula": r"planetary nebula|intracluster pn\b",
    "radio_hi": r"\bWALLABY\b|21.cm|neutral hydrogen|H I cloud",
    "pulsar": r"pulsar|neutron star",
    "fields": r"0411.4819|0414.2.4612|FCC ?120|UDS.?16442|UDS.?28473|116.28YT|2024.1.00100.L",
}


def api(path):
    return json.loads(
        subprocess.check_output(["gh", "api", "repos/macrogrants/skydex/" + path])
    )


if __name__ == "__main__":
    head = sys.argv[1] if len(sys.argv) > 1 else api("commits/main")["sha"]
    cache = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    tree = api("git/trees/" + head + "?recursive=1")
    assert not tree["truncated"]
    paths = [
        t for t in tree["tree"] if re.fullmatch("findings/[^_/][^/]*[.]md", t["path"])
    ]

    def get(t):
        f = t["path"]

        def ok(b):
            return (
                hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()
                == t["sha"]
            )

        b = (cache / f).read_bytes() if cache and (cache / f).is_file() else b""
        if not ok(b):
            r = requests.get(
                "https://raw.githubusercontent.com/macrogrants/skydex/"
                + head
                + "/"
                + f,
                timeout=40,
            )
            r.raise_for_status()
            b = r.content
        assert ok(b)
        text = b.decode("utf-8-sig")
        try:
            m = yaml.load(
                text.split("---", 2)[1],
                Loader=yaml.CSafeLoader
                if hasattr(yaml, "CSafeLoader")
                else yaml.SafeLoader,
            )
            if not isinstance(m, dict):
                raise TypeError
            label = " ".join(
                str(m.get(k, ""))
                for k in ("kind", "name", "short_description", "claim")
            )
            state = "withdrawn" if m.get("withdrawn") else "included"
        except (yaml.YAMLError, IndexError, TypeError):
            state = "unparsed"
            label = ""
        return {
            "file": f,
            "sha": t["sha"],
            "state": state,
            **{
                k: int(
                    bool(re.search(p, text if k == "fields" else label, re.IGNORECASE))
                )
                for k, p in patterns.items()
            },
            **{
                "body_" + k: int(bool(re.search(p, text, re.IGNORECASE)))
                for k, p in patterns.items()
                if k in ["muse", "alma", "planetary_nebula", "radio_hi"]
            },
        }

    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(get, paths))
    with open("skydex.csv", "w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    Path("revision.txt").write_text(head + "\n")
    print(
        head,
        len(rows),
        sum(r["state"] == "included" for r in rows),
        {k: sum(r[k] for r in rows if r["state"] == "included") for k in patterns},
    )
