"""Recover the source rows from the version of KAOSS accessed by the literature search."""

from common import *
import subprocess


def main():
    url = "https://arxiv.org/pdf/2612.08205"
    expected = "4cc4a1f664f55d259464a73476e4b9146540ce474e73ec542eefabcf0fed18ae"
    p = cache / "kaoss.pdf"
    assert download(url, p) == expected, (
        "Check the paper version before updating the record"
    )
    text = subprocess.check_output(["pdftotext", "-layout", str(p), "-"]).decode()
    rows = []
    for label, key in [("A1", "02:17:20.02"), ("A2", "SF"), ("A3", "T23")]:
        row = next(
            line for line in text.splitlines() if "AS2UDS0116.0" in line and key in line
        )
        rows.append(
            dict(
                url=url,
                sha256=expected,
                table=label,
                row=" ".join(row.split()[: {"A1": 11, "A2": None, "A3": 11}[label]]),
            )
        )
    save("kaoss", rows)


if __name__ == "__main__":
    main()
