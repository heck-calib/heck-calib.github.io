#!/usr/bin/env python
"""Rasterize Fig. 1 (vector PDF) and cut it into animatable layers.

The figure is rasterized with Ghostscript at the dpi that reproduces
static/images/teaser.png bit-exactly (2000 px wide).  Each animatable element
is a crop of that rasterization plus a float mask; the "base" is the page with
every element painted out (empty panels + titles).  Compositing all elements at
full alpha on top of the base reproduces the original pixels exactly, which is
what makes the held frame of the video identical to teaser.png.

Usage: build_layers.py FIG1_PDF WORKDIR
Writes WORKDIR/full.png, WORKDIR/layers.npz and WORKDIR/debug_layers.png.
"""
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

PAGE_W_PT = 489.6
OUT_W = 2000
DPI = 72.0 * OUT_W / PAGE_W_PT  # 294.1176...


def rasterize(pdf, out_png):
    cmd = ["gs", "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=png16m",
           f"-r{DPI:.10f}", "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
           f"-sOutputFile={out_png}", pdf]
    subprocess.run(cmd, check=True)


def rect_mask(shape, rects, excl=()):
    m = np.zeros(shape[:2], np.float32)
    for x0, y0, x1, y1 in rects:
        m[y0:y1, x0:x1] = 1.0
    for x0, y0, x1, y1 in excl:
        m[y0:y1, x0:x1] = 0.0
    return m


def purple_mask(hsv, smin=12, min_area=4, dilate=5):
    """Binary mask of the purple point cloud (hue 123..172 in OpenCV units).

    Connected components smaller than min_area (JPEG speckle in the photos) are
    dropped before the mask is dilated so that it fully covers anti-aliased edges.
    """
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    m = ((h >= 123) & (h <= 172) & (s >= smin) & (v >= 50)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    small = np.where(stats[:, cv2.CC_STAT_AREA] < min_area)[0]
    m[np.isin(lab, small)] = 0
    if dilate:
        m = cv2.dilate(m, np.ones((dilate, dilate), np.uint8))
    return m


def axis_mask(hsv):
    """Saturated red/green/blue pixels (coordinate-frame arrows)."""
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    sat = s >= 60
    red = sat & ((h < 12) | (h > 174))
    green = sat & (h >= 35) & (h <= 85)
    blue = sat & (h >= 95) & (h <= 122)
    return (red | green | blue).astype(np.uint8)


def remove_points(rgb, hsv, keep=None, smin=12, min_area=4):
    """Return (scene_without_purple, dilated_purple_mask) for a crop.

    The axes are excluded from the inpainting source so that their colour does
    not smear onto the floor; inside the point mask they are simply interrupted.
    """
    pm = purple_mask(hsv, smin=smin, min_area=min_area)
    if keep is not None:
        pm = pm * (1 - keep)
    src_mask = np.maximum(pm, cv2.dilate(axis_mask(hsv), np.ones((3, 3), np.uint8)))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    inp = cv2.inpaint(bgr, src_mask, 4, cv2.INPAINT_TELEA)
    inp = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB)
    out = rgb.copy()
    out[pm > 0] = inp[pm > 0]
    return out, pm.astype(np.float32)


def main(pdf, work):
    os.makedirs(work, exist_ok=True)
    full_png = os.path.join(work, "full.png")
    rasterize(pdf, full_png)
    im = np.asarray(Image.open(full_png).convert("RGB"))
    H, W = im.shape[:2]
    hsv_full = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    nonwhite = ((im.min(axis=2) < 250)).astype(np.float32)

    layers = {}

    def add(name, bbox, mask=None, rgb=None, **extra):
        x0, y0, x1, y1 = bbox
        crop = im[y0:y1, x0:x1] if rgb is None else rgb
        m = np.ones(crop.shape[:2], np.float32) if mask is None else mask
        layers[name] = dict(bbox=np.array(bbox), rgb=crop.astype(np.uint8), mask=m.astype(np.float32), **extra)

    # ---------------- Panel 2: Training Data Synthesis ----------------
    add("urdf", (1650, 145, 1875, 232))
    add("arrow_a", (1674, 236, 1702, 281))
    # depth-image stack: front sheet + offset between sheets (for the fan-out)
    add("stack", (1540, 287, 1836, 517),
        front=im[319:517, 1541:1804].copy(), front_xy=np.array([1541, 319]), sheet_d=np.array([16, -16]))
    add("arrow_b", (1674, 523, 1702, 568))
    add("data", (1640, 571, 1848, 667))
    # training arrow: three strips + arrowhead, with a path parameter per pixel
    bx = (1130, 303, 1637, 629)
    sub = im[bx[1]:bx[3], bx[0]:bx[2]]
    yy, xx = np.mgrid[bx[1]:bx[3], bx[0]:bx[2]]
    stripA = (xx >= 1352) & (xx <= 1636) & (yy >= 612) & (yy <= 628)
    stripB = (xx >= 1352) & (xx <= 1366) & (yy >= 312) & (yy <= 628)
    stripC = (xx >= 1130) & (xx <= 1366) & (yy >= 303) & (yy <= 335)
    dark = sub.min(axis=2) < 235
    m = ((stripA | stripB | stripC) & dark).astype(np.float32)
    param = np.where(stripA & ~stripB, 1636 - xx,
                     np.where(stripB & ~(stripC & (yy < 312 + 20) & (xx < 1352)), 277 + (623 - yy), 0)).astype(np.float32)
    param = np.where(stripC & ~stripB, 581 + (1362 - xx), param)
    # corner cells: B wins where both B and A/C overlap (already handled by order)
    add("train_arrow", bx, mask=m, param=param, param_max=np.float32(581 + (1362 - 1130)))
    add("training_txt", (1385, 556, 1529, 605))
    add("heck", (943, 279, 1129, 359))

    # ---------------- Panel 1: Hand-eye calibration ----------------
    rb = (85, 140, 540, 695)
    rregion = rect_mask((rb[3] - rb[1], rb[2] - rb[0]), [(0, 0, rb[2] - rb[0], rb[3] - rb[1])],
                        excl=[(466 - rb[0], 626 - rb[1], rb[2] - rb[0], rb[3] - rb[1])])
    rcrop = im[rb[1]:rb[3], rb[0]:rb[2]]
    scene, pm = remove_points(rcrop, hsv_full[rb[1]:rb[3], rb[0]:rb[2]])
    add("robot", rb, mask=rregion, rgb=scene, pts_rgb=rcrop.copy(), pts_mask=pm * rregion)

    # depth image + frustum lines (up to the GT camera), minus the est-camera red axis
    db = (585, 268, 822, 520)
    dmask = rect_mask((db[3] - db[1], db[2] - db[0]), [(0, 0, db[2] - db[0], db[3] - db[1])],
                      excl=[(790 - db[0], 0, db[2] - db[0], 338 - db[1])])
    add("depth", db, mask=dmask)

    # estimation camera vs. curved arrow (split along the white gap between them)
    ub = (798, 236, 918, 402)
    yy, xx = np.mgrid[ub[1]:ub[3], ub[0]:ub[2]]
    usub = im[ub[1]:ub[3], ub[0]:ub[2]]
    uhsv = hsv_full[ub[1]:ub[3], ub[0]:ub[2]]
    nw = (usub.min(axis=2) < 250)
    beige = (uhsv[..., 0] >= 10) & (uhsv[..., 0] <= 35) & (uhsv[..., 1] >= 30)
    arrow_side = ((xx - 850) * 22 + (yy - 304) * 34) > 0
    arrow = nw & arrow_side & (xx >= 850) & (yy >= 282) & (yy < 400) & ~beige
    arrow = cv2.morphologyEx(arrow.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
    arrow = cv2.dilate(arrow.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & nw & arrow_side & (yy >= 281) & (xx >= 849)
    cam_region = (yy < 352) & ~arrow
    add("cam_est", ub, mask=cam_region.astype(np.float32))
    add("arc_arrow", ub, mask=arrow.astype(np.float32), sweep_y=np.array([282, 400]))
    # GT camera: everything else in its box that is not the arrow
    gb = (822, 352, 918, 492)
    gmask = np.ones((gb[3] - gb[1], gb[2] - gb[0]), np.float32)
    # subtract arrow pixels that fall inside the GT box
    oy, ox = ub[1] - gb[1], ub[0] - gb[0]
    arr_full = np.zeros((H, W), bool)
    arr_full[ub[1]:ub[3], ub[0]:ub[2]] = arrow
    gmask *= (~arr_full[gb[1]:gb[3], gb[0]:gb[2]]).astype(np.float32)
    # the est-camera box also covers [822..918]x[352..402] -> remove that from GT box to avoid double coverage
    est_full = np.zeros((H, W), bool)
    est_full[ub[1]:ub[3], ub[0]:ub[2]] = cam_region
    gmask *= (~est_full[gb[1]:gb[3], gb[0]:gb[2]]).astype(np.float32)
    add("cam_gt", gb, mask=gmask)

    add("est_txt", (898, 203, 1100, 250))
    add("gt_txt", (935, 409, 1178, 457))
    add("depth_txt", (544, 527, 767, 575))
    add("legend", (469, 628, 1206, 676))

    # ---------------- Panel 3: Refinement frames ----------------
    for k in range(3):
        fx0 = 74 + 641 * k
        fb = (fx0 - 1, 852, fx0 + 571, 1236)  # 1-px anti-aliased edge around the photo
        fcrop = im[fb[1]:fb[3], fb[0]:fb[2]]
        fhsv = hsv_full[fb[1]:fb[3], fb[0]:fb[2]]
        keep = np.zeros(fcrop.shape[:2], np.uint8)
        keep[:, 451:] = 1  # estimated camera lives at the right; it stays with the scene
        scene, pm = remove_points(fcrop, fhsv, keep=keep, smin=32, min_area=6)
        add(f"frame{k+1}", fb, rgb=scene, pts_rgb=fcrop.copy(), pts_mask=pm)
    add("frame_arrow1", (653, 1029, 706, 1059))
    add("frame_arrow2", (1294, 1029, 1347, 1059))

    # ---------------- base: everything painted out ----------------
    base = im.copy()
    for name, L in layers.items():
        x0, y0, x1, y1 = L["bbox"]
        m = L["mask"][..., None]
        if name in ("robot",):
            m = np.maximum(m, L["pts_mask"][..., None])
        reg = base[y0:y1, x0:x1].astype(np.float32)
        base[y0:y1, x0:x1] = (reg * (1 - m) + 255 * m).round().astype(np.uint8)

    # sanity: compositing everything at alpha 1 must give back the original
    canvas = base.astype(np.float32).copy()
    for name, L in layers.items():
        x0, y0, x1, y1 = L["bbox"]
        m = L["mask"][..., None]
        reg = canvas[y0:y1, x0:x1]
        canvas[y0:y1, x0:x1] = reg * (1 - m) + L["rgb"].astype(np.float32) * m
        if "pts_mask" in L:
            pm = L["pts_mask"][..., None]
            reg = canvas[y0:y1, x0:x1]
            canvas[y0:y1, x0:x1] = reg * (1 - pm) + L["pts_rgb"].astype(np.float32) * pm
    diff = np.abs(canvas.round() - im.astype(np.float32))
    print(f"full-composite check: mean abs diff {diff.mean():.5f}, max {diff.max():.1f}")
    leftover = nonwhite * (base.min(axis=2) < 250)
    print("non-white pixels remaining in base (panels/titles):", int(leftover.sum()))

    out = dict(base=base, full=im)
    for name, L in layers.items():
        for k, v in L.items():
            out[f"{name}/{k}"] = v
    np.savez_compressed(os.path.join(work, "layers.npz"), **out)

    # debug sheet: base + each element's own content on white
    dbg = base.copy()
    for name, L in layers.items():
        x0, y0, x1, y1 = L["bbox"]
        cv2.rectangle(dbg, (int(x0), int(y0)), (int(x1) - 1, int(y1) - 1), (255, 0, 0), 1)
    Image.fromarray(dbg).save(os.path.join(work, "debug_base.png"))
    tiles = []
    for name in ["robot", "depth", "cam_est", "arc_arrow", "cam_gt", "frame1", "stack", "train_arrow"]:
        L = layers[name]
        white = np.full_like(L["rgb"], 255)
        m = L["mask"][..., None]
        t = (white * (1 - m) + L["rgb"] * m).astype(np.uint8)
        tiles.append((name, t))
        if "pts_mask" in L:
            pm = L["pts_mask"][..., None]
            tiles.append((name + "_pts", (white * (1 - pm) + L["pts_rgb"] * pm).astype(np.uint8)))
    hmax = max(t.shape[0] for _, t in tiles)
    row = [np.pad(t, ((0, hmax - t.shape[0]), (0, 8), (0, 0)), constant_values=200) for _, t in tiles]
    Image.fromarray(np.hstack(row)).save(os.path.join(work, "debug_layers.png"))
    print("wrote", os.path.join(work, "layers.npz"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
