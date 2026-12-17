"""Targeted VizieR Gaia DR3 positional check. A match is a possible counterpart."""
import math
from catalogs import options, run

SOURCE = "I/355/gaiadr3"
HOST = "vizier.cfa.harvard.edu"


def vizier(t, host):
    return f"https://{host}/viz-bin/asu-tsv", {
        "-source": SOURCE, "-c": t["ra"]+" "+t["dec"], "-c.rs": 10,
        "-out.max": 50, "-out.add": "_r,_RAJ,_DEJ", "-sort": "_r"}


def parse_vizier(raw, t):
    text = raw.decode("utf-8", errors="replace")
    if ("#INFO\tservice_protocol=ASU" not in text or "#Name: "+SOURCE+"\n" not in text
            or any(word in text.lower() for word in ["#error", "error=", "warning=", "overflow"])):
        raise ValueError("unverified ASU response")
    lines = [line.split("\t") for line in text.splitlines() if line.strip() and not line.startswith("#")]
    # ASU-TSV suppresses all data headers for a zero-row result. Require the
    # complete requested schema, including the last column and terminator.
    if (not lines and "#Column\tSource\t" in text and text.endswith("\n")
            and text.rstrip().splitlines()[-1].startswith("#Column\tDEJ2000\t")
            and text.rstrip().endswith("[ucd=pos.eq.dec]")):
        return []
    if (len(lines) < 3 or lines[0][0] != "_r" or lines[1][0].strip() != "arcsec"
            or not lines[2][0].startswith("---")):
        raise ValueError("missing table or units")
    idx = lines[0].index("Source")
    hits = []
    for fields in lines[3:]:
        if len(fields) <= idx or not fields[idx].strip().isdigit():
            raise ValueError("bad Gaia row")
        d = float(fields[0])
        if not math.isfinite(d) or not 0 <= d <= 10.001:
            raise ValueError("bad separation")
        hits.append([d, fields[idx].strip()])
    if len(hits) >= 50:
        raise ValueError("possible truncation")
    return sorted(hits)


if __name__ == "__main__":
    run(options(), "VizieR-GaiaDR3", [HOST], vizier, parse_vizier)
