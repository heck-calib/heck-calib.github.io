#!/usr/bin/env python
"""Compose the animated teaser from the layers produced by build_layers.py.

Storyboard (seconds are scaled by TIME_SCALE so the whole clip fits DURATION):
  act 1  Training Data Synthesis: URDF, arrow, depth-image stack fans out,
         arrow, data cylinder, "Training" arrow draws into the HECK pill.
  act 2  Hand-eye panel: robot model, observed points settle onto it, ground-
         truth camera, depth image, estimated camera slides in, the estimate->
         ground-truth arrow draws on, legend.
  act 3  Refinement: frames 1-3 appear in turn with their arrows; in each frame
         the points settle onto the robot.
  hold   complete figure (identical to static/images/teaser.png)
  out    everything eases back to the empty panels so the loop restarts cleanly.

Usage:
  render_video.py WORKDIR --video OUT.mp4            render all frames + encode
  render_video.py WORKDIR --stills DIR --times 1.2,4.5  write PNG stills
  render_video.py WORKDIR --check OUT.mp4 --png teaser.png   verify diffs
"""
import argparse
import multiprocessing as mp
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

FPS = 30
DURATION = 13.8          # seconds, total clip length (loop period)
HOLD_START_RAW = 11.5    # raw-time end of the build-up
TIME_SCALE = 11.0 / HOLD_START_RAW   # raw storyboard times -> real seconds
HOLD_END = 12.9          # real seconds: start of the ease-out
# the ease-out runs from HOLD_END to DURATION (0.9 s)

_L = None  # layers, loaded lazily (shared with forked workers)


def layers():
    global _L
    return _L


def ease(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def seg(t, t0, t1):
    """Eased progress 0..1 of t between raw storyboard times t0..t1."""
    t0, t1 = t0 * TIME_SCALE, t1 * TIME_SCALE
    return float(ease((t - t0) / (t1 - t0)))


def reveal(coord, p, c0, c1, edge):
    """Soft wipe: 1 where coord is behind the front, 0 ahead of it."""
    if p <= 0.0:
        return np.zeros_like(coord, np.float32)
    if p >= 1.0:
        return np.ones_like(coord, np.float32)
    front = c0 + p * (c1 - c0 + edge)
    return np.clip((front - coord) / edge, 0.0, 1.0).astype(np.float32)


def shift(img, dx, dy, fill):
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        return img
    h, w = img.shape[:2]
    M = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def blend(canvas, rgb, a, bbox, dx=0.0, dy=0.0):
    """canvas[bbox] = canvas*(1-a) + rgb*a, optionally translating rgb and a."""
    x0, y0, x1, y1 = [int(v) for v in bbox]
    if np.max(a) <= 0.0:
        return
    rgb = rgb.astype(np.float32)
    if dx or dy:
        rgb = shift(rgb, dx, dy, (255, 255, 255))
        a = shift(a, dx, dy, 0)
    reg = canvas[y0:y1, x0:x1]
    a3 = a[..., None]
    reg *= (1.0 - a3)
    reg += rgb * a3


def L(name, key="rgb"):
    return layers()[f"{name}/{key}"]


def fade(canvas, name, a, dx=0.0, dy=0.0, g=1.0):
    if a * g <= 0.0:
        return
    blend(canvas, L(name), L(name, "mask") * (a * g), L(name, "bbox"), dx, dy)


def wipe(canvas, name, p, axis, c0, c1, edge, g=1.0):
    if p <= 0.0 or g <= 0.0:
        return
    bbox = L(name, "bbox")
    h, w = L(name, "mask").shape
    if axis == "y":
        coord = (np.arange(h, dtype=np.float32) + bbox[1])[:, None].repeat(w, 1)
    else:
        coord = (np.arange(w, dtype=np.float32) + bbox[0])[None, :].repeat(h, 0)
    a = L(name, "mask") * reveal(coord, p, c0, c1, edge) * g
    blend(canvas, L(name), a, bbox)


def points(canvas, name, a, dx0, dy0, g=1.0):
    """Purple points fade in while sliding from (dx0, dy0) onto their place."""
    if a <= 0.0 or g <= 0.0:
        return
    pm = L(name, "pts_mask")
    blend(canvas, L(name, "pts_rgb"), pm * (a * g), L(name, "bbox"), dx0 * (1 - a), dy0 * (1 - a))


def stack(canvas, t, g):
    """Depth-image stack: three sheets start on top of each other and fan out."""
    a = seg(t, 0.90, 1.35)
    if a <= 0.0 or g <= 0.0:
        return
    p = seg(t, 1.00, 1.95)           # fan-out progress
    w = seg(t, 1.80, 2.00)           # crossfade synthetic -> real crop
    bbox = L("stack", "bbox")
    real = L("stack").astype(np.float32)
    if w >= 1.0:
        blend(canvas, real, np.ones(real.shape[:2], np.float32) * (a * g), bbox)
        return
    front = L("stack", "front").astype(np.float32)
    fx, fy = L("stack", "front_xy") - bbox[:2]
    d = L("stack", "sheet_d").astype(np.float32)
    h, wd = real.shape[:2]
    synth = np.full_like(real, 255.0)
    cover = np.zeros((h, wd), np.float32)
    fh, fw = front.shape[:2]
    for k in (2, 1, 0):
        ox, oy = fx + d[0] * k * p, fy + d[1] * k * p
        M = np.array([[1, 0, ox], [0, 1, oy]], np.float32)
        sheet = cv2.warpAffine(front, M, (wd, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        sm = cv2.warpAffine(np.ones((fh, fw), np.float32), M, (wd, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        synth = synth * (1 - sm[..., None]) + sheet * sm[..., None]
        cover = np.maximum(cover, sm)
    rgb = synth * (1 - w) + real * w
    m = cover * (1 - w) + w
    blend(canvas, rgb, m * (a * g), bbox)


def train_arrow(canvas, t, g):
    p = seg(t, 2.70, 3.70)
    if p <= 0.0 or g <= 0.0:
        return
    param = L("train_arrow", "param")
    pmax = float(L("train_arrow", "param_max"))
    a = L("train_arrow", "mask") * reveal(param, p, 0.0, pmax, 14.0) * g
    blend(canvas, L("train_arrow"), a, L("train_arrow", "bbox"))


def compose(t):
    """Return the RGB frame (uint8) at real time t (seconds)."""
    canvas = layers()["base"].astype(np.float32).copy()
    # global ease-out; reaches exactly 0 on the last frame so that it equals frame 0
    g = 1.0 - float(ease((t - HOLD_END) / (DURATION - 1.0 / FPS - HOLD_END)))
    if g <= 0.0:
        return canvas.round().astype(np.uint8)

    # ---- act 1: Training Data Synthesis
    a = seg(t, 0.15, 0.75)
    fade(canvas, "urdf", a, dy=-10 * (1 - a), g=g)
    wipe(canvas, "arrow_a", seg(t, 0.65, 0.95), "y", 236, 281, 10, g)
    stack(canvas, t, g)
    wipe(canvas, "arrow_b", seg(t, 1.95, 2.25), "y", 523, 568, 10, g)
    a = seg(t, 2.20, 2.70)
    fade(canvas, "data", a, dy=8 * (1 - a), g=g)
    train_arrow(canvas, t, g)
    fade(canvas, "training_txt", seg(t, 2.85, 3.35), g=g)
    fade(canvas, "heck", seg(t, 3.50, 3.95), g=g)

    # ---- act 2: Hand-Eye Calibration from Kinematics
    fade(canvas, "robot", seg(t, 3.90, 4.60), g=g)
    points(canvas, "robot", seg(t, 4.50, 5.40), 10, -18, g)
    fade(canvas, "cam_gt", seg(t, 5.30, 5.80), g=g)
    fade(canvas, "gt_txt", seg(t, 5.45, 5.95), g=g)
    fade(canvas, "depth", seg(t, 5.60, 6.20), g=g)
    fade(canvas, "depth_txt", seg(t, 5.80, 6.30), g=g)
    a = seg(t, 6.20, 6.80)
    fade(canvas, "cam_est", a, dx=26 * (1 - a), dy=-22 * (1 - a), g=g)
    fade(canvas, "est_txt", seg(t, 6.35, 6.85), g=g)
    wipe(canvas, "arc_arrow", seg(t, 6.85, 7.50), "y", 282, 400, 18, g)
    fade(canvas, "legend", seg(t, 7.20, 7.70), g=g)

    # ---- act 3: Refinement through Ordinary Robot Motion
    fade(canvas, "frame1", seg(t, 7.70, 8.30), g=g)
    points(canvas, "frame1", seg(t, 8.10, 8.90), -20, -12, g)
    wipe(canvas, "frame_arrow1", seg(t, 8.80, 9.05), "x", 653, 706, 10, g)
    fade(canvas, "frame2", seg(t, 9.00, 9.60), g=g)
    points(canvas, "frame2", seg(t, 9.40, 10.20), -14, -10, g)
    wipe(canvas, "frame_arrow2", seg(t, 10.10, 10.35), "x", 1294, 1347, 10, g)
    fade(canvas, "frame3", seg(t, 10.30, 10.90), g=g)
    points(canvas, "frame3", seg(t, 10.70, 11.50), -8, -6, g)

    return np.clip(canvas, 0, 255).round().astype(np.uint8)


# ----------------------------------------------------------------------------
def _init(npz):
    global _L
    _L = dict(np.load(npz))


def _render_one(args):
    i, path = args
    frame = compose(i / FPS)
    Image.fromarray(frame).save(path, compress_level=1)
    return i


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def render_video(work, out, workers, crf, reuse_frames=False):
    npz = os.path.join(work, "layers.npz")
    fdir = os.path.join(work, "frames")
    n = int(round(DURATION * FPS))
    if not reuse_frames:
        if os.path.isdir(fdir):
            shutil.rmtree(fdir)
        os.makedirs(fdir)
        jobs = [(i, os.path.join(fdir, f"{i:05d}.png")) for i in range(n)]
        with mp.get_context("fork").Pool(workers, initializer=_init, initargs=(npz,)) as pool:
            for k, _ in enumerate(pool.imap_unordered(_render_one, jobs, chunksize=4)):
                if k % 60 == 0:
                    print(f"  rendered {k}/{n}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(FPS),
           "-i", os.path.join(fdir, "%05d.png"),
           "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", "-an", "-r", str(FPS), out]
    subprocess.run(cmd, check=True)
    print("wrote", out, f"{os.path.getsize(out) / 1e6:.2f} MB")


def render_stills(work, outdir, times):
    _init(os.path.join(work, "layers.npz"))
    os.makedirs(outdir, exist_ok=True)
    for t in times:
        p = os.path.join(outdir, f"keyframe_{t:05.2f}s.png")
        Image.fromarray(compose(t)).save(p)
        print("wrote", p)


def check(work, video, png):
    """Report hold-frame diff vs the PNG, first-vs-last frame diff, and metadata."""
    ff = ffmpeg_exe()
    tmp = os.path.join(work, "_check")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", video, "-fps_mode", "passthrough",
                    os.path.join(tmp, "f%05d.png")], check=True)
    frames = sorted(f for f in os.listdir(tmp) if f.startswith("f"))
    n = len(frames)
    rd = lambda f: np.asarray(Image.open(os.path.join(tmp, f)).convert("RGB")).astype(np.float32)
    first, last = rd(frames[0]), rd(frames[-1])
    hold_i = int(round((HOLD_END - 0.3) * FPS))
    hold = rd(frames[hold_i])
    ref = np.asarray(Image.open(png).convert("RGB")).astype(np.float32)
    print(f"frames: {n}  duration: {n / FPS:.3f} s  resolution: {first.shape[1]}x{first.shape[0]}")
    print(f"file size: {os.path.getsize(video) / 1e6:.3f} MB")
    print(f"hold frame #{hold_i} vs {os.path.basename(png)}: mean abs diff {np.abs(hold - ref).mean():.4f} "
          f"(max {np.abs(hold - ref).max():.0f})")
    print(f"first vs last frame: mean abs diff {np.abs(first - last).mean():.4f} (max {np.abs(first - last).max():.0f})")
    shutil.rmtree(tmp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--video")
    ap.add_argument("--stills")
    ap.add_argument("--times", default="0.0,2.9,5.1,7.3,10.4")
    ap.add_argument("--check")
    ap.add_argument("--png")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--crf", type=int, default=14)
    ap.add_argument("--reuse-frames", action="store_true", help="only re-encode WORKDIR/frames")
    args = ap.parse_args()
    if args.stills:
        render_stills(args.work, args.stills, [float(v) for v in args.times.split(",")])
    if args.video:
        render_video(args.work, args.video, args.workers, args.crf, args.reuse_frames)
    if args.check:
        check(args.work, args.check, args.png)
