"""Validate and export the exact upload tree. Run locally with PyYAML."""

from pathlib import Path
import hashlib, zipfile, sys
import yaml

base = Path(__file__).resolve().parents[1]
root = base / "skydex"
slug = "jwst-j0454-sw"
page = "findings/" + slug + ".md"
meta = yaml.safe_load((root / page).read_text().split("---", 2)[1])
files = {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}
links = [t["path"] for t in meta["reproduce"]["files"]]
images = [meta["images"][key] for key in ("figure", "cutout")]
assert (
    meta["id"] == slug
    and meta["reported_to"] == "not yet"
    and len(links) == len(set(links))
)
assert set(files) == {page, *images, *links}
assert all(f.startswith("findings/code/" + slug + "/") for f in links)
assert all(f.startswith("findings/assets/" + slug + "/") for f in images)
assert all(
    p.stat().st_size <= (150 if name in images else 500) * 1024
    for name, p in files.items()
)
summary = (base / "review" / "check.md").read_text()
hashes = []
for name, p in sorted(files.items()):
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha[:16] in summary, "Run the upstream validator on " + name
    hashes.append(f"{sha}  {name}")
manifest = base / "SHA256SUMS"
content = "\n".join(hashes) + "\n"
if "--seal" in sys.argv:
    manifest.write_text(content)
assert manifest.read_text() == content, "Source changed after validation"
if "--export" in sys.argv:
    dest = Path(sys.argv[sys.argv.index("--export") + 1])
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files):
            z.write(files[f], f)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None and sorted(z.namelist()) == sorted(files)
        for f, p in files.items():
            assert z.read(f) == p.read_bytes()
print(len(files), "files sealed against the local SkyDex check")
