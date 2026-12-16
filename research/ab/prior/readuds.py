from uds import *


def getpdf(id):
    url = "https://arxiv.org/pdf/" + id
    r = requests.get(url, timeout=50)
    row = dict(
        url=url,
        status=r.status_code,
        hash=hashlib.sha256(r.content).hexdigest(),
        hits="",
    )
    if r.content.startswith(b"%PDF"):
        t = subprocess.run(
            ["pdftotext", "-layout", "-", "-"], input=r.content, capture_output=True
        ).stdout.decode()
        open("/tmp/uds" + id, "w").write(t)
        import re

        row["hits"] = " | ".join(
            line.strip()[:210]
            for line in t.splitlines()
            if re.search(r"0116\b|2\.22[2345]\b|17159|17519|02[: ]17[: ]20\.0", line)
        )[:600]
    return row


with ThreadPoolExecutor(3) as ex:
    write(
        "pdfs",
        list(
            ex.map(
                getpdf,
                [
                    "2009.03341",
                    "2301.05720",
                    "2612.08205",
                    "2604.18700",
                    "1903.02602",
                    "1910.07524",
                    "2010.06605",
                ],
            )
        ),
    )
