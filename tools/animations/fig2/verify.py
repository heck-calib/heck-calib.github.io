#!/usr/bin/env python
"""Check static/videos/pipeline.mp4 against the brief: duration, size, resolution,
hold frame vs static/images/pipeline.png, and first vs last frame (loop seam)."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PNG = os.path.join(REPO, "static", "images", "pipeline.png")
MP4 = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "static", "videos", "pipeline.mp4")


def ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def grab(t, out, from_end=False):
    cmd = [ffmpeg(), "-y", "-loglevel", "error"]
    if from_end:
        cmd += ["-sseof", "-0.05", "-i", MP4, "-update", "1", "-frames:v", "1", out]
    else:
        cmd += ["-ss", f"{t:.3f}", "-i", MP4, "-frames:v", "1", out]
    subprocess.check_call(cmd)
    return np.asarray(Image.open(out).convert("RGB")).astype(float)


def main():
    ref = np.asarray(Image.open(PNG).convert("RGB")).astype(float)
    info = subprocess.check_output([ffmpeg(), "-i", MP4], stderr=subprocess.STDOUT, text=True, errors="replace") \
        if False else None
    # stream info via ffmpeg's own probe output
    p = subprocess.run([ffmpeg(), "-i", MP4, "-f", "null", "-"], capture_output=True, text=True)
    hdr = p.stderr
    dur = [l for l in hdr.splitlines() if "Duration:" in l][0].strip()
    vid = [l for l in hdr.splitlines() if "Video:" in l][0].strip()
    nframes = [l for l in hdr.splitlines() if l.startswith("frame=")]
    print("file     :", MP4)
    print("size     : %.3f MB" % (os.path.getsize(MP4) / 1e6))
    print("header   :", dur)
    print("stream   :", vid)
    if nframes:
        print("decoded  :", nframes[-1].split("fps")[0].strip())
    with tempfile.TemporaryDirectory() as td:
        first = grab(0.0, os.path.join(td, "first.png"))
        last = grab(0.0, os.path.join(td, "last.png"), from_end=True)
        holds = [grab(t, os.path.join(td, f"hold{t}.png")) for t in (16.7, 17.5, 18.3)]
        print("resolution: %dx%d (PNG %dx%d)" % (first.shape[1], first.shape[0], ref.shape[1], ref.shape[0]))
        for t, h in zip((16.7, 17.5, 18.3), holds):
            d = np.abs(h - ref)
            print("hold t=%.1fs vs PNG : mean abs diff %.3f, max %d, 99.9th pct %.1f" % (t, d.mean(), d.max(), np.percentile(d, 99.9)))
        d = np.abs(first - last)
        print("first vs last frame : mean abs diff %.3f, max %d" % (d.mean(), d.max()))
        d = np.abs(first - ref)
        print("first frame vs PNG  : mean abs diff %.3f (opening state is the empty panels)" % d.mean())


if __name__ == "__main__":
    main()
