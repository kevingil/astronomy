import subprocess

from fetch import cache, jobs

items = [
    ("environment.pdf", "https://arxiv.org/pdf/2612.28618"),
    ("source.tar", "https://arxiv.org/src/2612.28618"),
    ("environment.html", "https://arxiv.org/html/2612.28618v1"),
]
jobs("priority.csv", items, 3)
subprocess.run(
    ["pdftotext", "-layout", str(cache / "environment.pdf"), str(cache / "paper.txt")]
)
