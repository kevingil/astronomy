"""Run-local provenance shared by CLI and MCP. Never mix two runs."""

import hashlib
import json
import platform
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.metadata import version
from pathlib import Path

from . import __version__

current = ContextVar("run_directory", default=None)
snapshot = ContextVar("tap_snapshot", default=None)


def load_snapshot(root):
    """Only successes with identical service, query and row limit can be reused."""
    if verify(root)["failed"]:
        raise ValueError("Cannot replay a failed run")
    index = {}
    for line in (root / "queries.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if rec["ok"]:
            path = root / rec["file"]
            if path.resolve().parent != (root / "responses").resolve():
                raise ValueError("Unexpected snapshot path")
            key = (rec["service"], rec["adql"], rec["maxrec"])
            if key in index and index[key] != path:
                raise ValueError("Ambiguous saved responses for the same query")
            index[key] = path
    return index


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str) + "\n")


@contextmanager
def run(outdir, **config):
    source = config.get("replay_tap")
    index = load_snapshot(Path(source)) if source else None
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Use an empty output directory: {out}")
    # Exclusive creation also guards against concurrent workers.
    with (out / "run.json").open("x") as f:
        json.dump(
            dict(
                config,
                python=platform.python_version(),
                xrayhunt=__version__,
                packages={k: version(k) for k in ("numpy", "astropy", "scipy", "pyvo", "requests")},
            ),
            f,
            indent=2,
            default=str,
            allow_nan=False,
        )
    token = current.set(out)
    cached = snapshot.set(index)
    try:
        yield out
    except Exception as exc:
        write(out / "failed.json", {"error": str(exc)})
        raise
    finally:
        current.reset(token)
        snapshot.reset(cached)
        write(
            out / "sha256.json",
            {
                str(p.relative_to(out)): sha256(p)
                for p in sorted(out.rglob("*"))
                if p.is_file() and p != out / "sha256.json"
            },
        )


def verify(outdir):
    root = Path(outdir)
    expected = json.loads((root / "sha256.json").read_text())
    actual = {
        str(p.relative_to(root)): sha256(p)
        for p in root.rglob("*")
        if p.is_file() and p != root / "sha256.json"
    }
    if "run.json" not in expected or expected != actual:
        raise ValueError("Missing, extra or changed evidence files")
    return {"files_verified": len(actual), "failed": "failed.json" in actual}
