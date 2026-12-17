"""Check a demo and make a phone-size review sheet. Requires FFmpeg and FFprobe."""
import argparse
import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path


def probe(path):
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate,duration", "-of", "json", str(path),
    ])
    stream = json.loads(raw)["streams"][0]
    length = float(stream["duration"])
    rate = Fraction(stream["avg_frame_rate"])
    print(f"{path}: {stream['width']} x {stream['height']}, {rate} fps, {length:g} s")
    return length, rate


def decode(path, *options):
    return subprocess.check_output([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-xerror", "-i", str(path),
        "-map", "0:v:0", "-an", *options,
    ])


def hashes(path):
    lines = decode(path, "-fps_mode", "passthrough", "-f", "framehash", "-").splitlines()
    return [line.rsplit(b",", 1)[-1] for line in lines if line and not line.startswith(b"#")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--gif", type=Path)
    parser.add_argument("--ending", type=Path, help="Exact excerpt from the end of the full video")
    parser.add_argument("--frames", nargs="+", type=float, help="Sample times in seconds at constant fps")
    parser.add_argument("--sheet", type=Path, help="New PNG file for the contact sheet")
    args = parser.parse_args()
    if bool(args.frames) != bool(args.sheet):
        parser.error("Supply --frames and --sheet together")
    length, rate = probe(args.video)
    full = hashes(args.video)
    if not full or abs(len(full) - length * rate) > 1:
        parser.error("Expected a complete constant-frame-rate video")
    if args.gif:
        gif_length, gif_rate = probe(args.gif)
        decode(args.gif, "-f", "null", "-")
        if abs(gif_length - length) > 1 / gif_rate:
            parser.error("GIF length differs by more than one GIF frame")
    if args.ending:
        _, tail_rate = probe(args.ending)
        tail = hashes(args.ending)
        if not tail or tail_rate != rate or full[-len(tail):] != tail:
            parser.error("Excerpt does not match the end of the full video")
        print(f"Matched all {len(tail)} ending frames")
    if args.sheet:
        if any(not 0 <= t < length for t in args.frames):
            parser.error("Choose times within the video")
        frames = sorted({min(len(full) - 1, int(t * rate)) for t in args.frames})
        selection = "+".join(f"eq(n,{n})" for n in frames)
        layout = f"3x{math.ceil(len(frames) / 3)}"
        filters = f"select='{selection}',scale=360:-1:flags=lanczos,tile={layout}:padding=2"
        decode(args.video, "-n", "-vf", filters, "-frames:v", "1", str(args.sheet))
        print(f"Review {args.sheet} in frame order {frames}")


if __name__ == "__main__":
    main()
