#!/usr/bin/env python
"""Animated version of Fig. 2 (HECK method overview) for the project page.

Pure-Python compositor: the static figure static/images/pipeline.png is cut into
rectangular (or color-keyed) regions, each region gets an "absent" image (flat
background or inpainted), and every video frame is a blend between the absent
state and the figure according to a per-element schedule (eased fades, wipes,
bar fills, one travelling sprite).  The complete figure (all weights = 1) is
bit-exact with pipeline.png, the hold frames are the PNG itself, and the final
second cross-fades back to the opening state so the clip loops seamlessly.

Usage (see README.md):
    python render_fig2.py --video            # full render -> static/videos/pipeline.mp4
    python render_fig2.py --keyframes        # 5 stills -> keyframes/
    python render_fig2.py --debug-rects      # overlay of all element rectangles
"""
import argparse
import math
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import scipy.ndimage as ndi
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC_PNG = os.path.join(REPO, "static", "images", "pipeline.png")
OUT_MP4 = os.path.join(REPO, "static", "videos", "pipeline.mp4")

FPS = 30
CONTENT_END = 16.5  # s, everything visible from here on
HOLD_END = 18.5     # s, start of the ease back to the opening state
TOTAL = 19.5        # s
NFRAMES = int(round(TOTAL * FPS))
GRAY = 245.0        # inner boxes (#f4f4f4 after JPEG round trip)
WHITE = 255.0

# ----------------------------------------------------------------------------- helpers

def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def ease_io(u):
    u = float(np.clip(u, 0.0, 1.0))
    return 4 * u ** 3 if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2


def band_mask(rect, a, b, hw):
    """Pixels of rect within hw px of segment a-b (coordinates in full image px)."""
    x0, y0, x1, y1 = rect
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    s = np.clip(((xx - ax) * dx + (yy - ay) * dy) / L2, 0, 1)
    d = np.hypot(xx - (ax + s * dx), yy - (ay + s * dy))
    return (d <= hw)


def rect_mask(rect, sub):
    x0, y0, x1, y1 = rect
    m = np.zeros((y1 - y0, x1 - x0), bool)
    sx0, sy0, sx1, sy1 = sub
    m[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = True
    return m


# ----------------------------------------------------------------------------- elements

class El:
    """One animated region of the figure."""

    def __init__(self, name, rect, anim, absent="white", key=None, mask=None,
                 soft=0.25, dilate=1, fill_holes=False, snap=249):
        self.name = name
        self.rect = tuple(int(v) for v in rect)
        self.anim = anim          # ('fade', t0, t1) | ('wipe', t0, t1, dir)
        self.absent_kind = absent  # 'white' | 'gray' | 'inpaint'
        self.key = key            # color key name (binary mask from B) or None
        self.mask_fn = mask       # explicit boolean mask (h, w) or None
        self.soft = soft
        self.dilate = dilate
        self.fill_holes = fill_holes
        self.snap = snap          # inpainted pixels brighter than this become pure white
        self.t0, self.t1 = anim[1], anim[2]

    # -- geometry -------------------------------------------------------------
    @property
    def shape(self):
        x0, y0, x1, y1 = self.rect
        return (y1 - y0, x1 - x0)

    def crop(self, img):
        x0, y0, x1, y1 = self.rect
        return img[y0:y1, x0:x1]

    def build_mask(self, B):
        """Binary mask of the element's own pixels (keys are evaluated on the figure)."""
        sub = self.crop(B)
        R, G, Bb = sub[..., 0], sub[..., 1], sub[..., 2]
        lum = sub.mean(2)
        if self.mask_fn is not None:
            m = self.mask_fn
        elif self.key is None:
            m = np.ones(self.shape, bool)
        elif self.key == "nonwhite":
            m = np.abs(sub - WHITE).max(2) > 6
        elif self.key == "green":
            m = (G - R > 7) & (G - Bb > 3)
        elif self.key == "ghost":  # pale green robot: anything that is neither white, beige nor the gray path
            beige = (R - Bb > 12)
            path = (np.abs(sub - sub.mean(2, keepdims=True)).max(2) < 8) & (lum < 215)
            m = (np.abs(sub - WHITE).max(2) > 6) & ~beige & ~path
        elif self.key == "blue":  # the selection ring; interior excluded (purple points also have B >> R)
            m = (Bb - R > 12) & (G - R > 5)
            m &= ~rect_mask(self.rect, (1172, 418, 2048, 630))
        elif self.key == "dark":  # score line (panel-border columns handled below)
            m = lum < 228
        else:
            raise ValueError(self.key)
        if self.key is not None or self.mask_fn is not None:
            if self.fill_holes:
                m = ndi.binary_fill_holes(m)
            if self.dilate:
                m = ndi.binary_dilation(m, iterations=self.dilate)
        if self.key == "dark":  # keep the gray panel border itself out of the mask
            xs = np.arange(self.rect[0], self.rect[2])
            border = (xs >= 654) & (xs <= 666)
            m[:, border] &= (lum[:, border] < 140)
        self.mask = m.astype(np.float32)
        # wipe field
        self.u = None
        if self.anim[0] == "wipe":
            h, w = self.shape
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            d = self.anim[3]
            if d == "lr":
                self.u = xx / max(w - 1, 1)
            elif d == "rl":
                self.u = 1 - xx / max(w - 1, 1)
            elif d == "tb":
                self.u = yy / max(h - 1, 1)
            elif d == "bt":
                self.u = 1 - yy / max(h - 1, 1)
            elif d == "ring":
                cx, cy = (w - 1) / 2, (h - 1) / 2
                th = np.arctan2(yy - cy, xx - cx)
                th0 = math.atan2(-cy, -cx)  # top-left corner, sweep clockwise
                self.u = np.mod(th - th0, 2 * math.pi) / (2 * math.pi)
            elif isinstance(d, tuple) and d[0] == "line":
                (ax, ay), (bx, by) = d[1], d[2]
                x0, y0 = self.rect[0], self.rect[1]
                dx, dy = bx - ax, by - ay
                self.u = np.clip(((xx + x0 - ax) * dx + (yy + y0 - ay) * dy) / (dx * dx + dy * dy), 0, 1)
            else:
                raise ValueError(d)

    def set_src(self, src):
        """src: the figure with every later element already removed. Computes the absent image."""
        self.src = src.copy()
        m = self.mask
        if self.absent_kind == "white":
            self.absent = np.full(src.shape, WHITE, np.float32)
        elif self.absent_kind == "gray":
            self.absent = np.full(src.shape, GRAY, np.float32)
        elif self.absent_kind == "inpaint":
            u8 = np.clip(src, 0, 255).astype(np.uint8)
            mk = (m > 0).astype(np.uint8) * 255
            self.absent = cv2.inpaint(u8, mk, 3, cv2.INPAINT_TELEA).astype(np.float32)
            near_white = self.absent.min(2) > self.snap  # remove faint inpainting texture on white
            self.absent[near_white] = WHITE
        elif isinstance(self.absent_kind, tuple) and self.absent_kind[0] == "lineinpaint":
            # fill a thin line from the pixels on both sides of it (keeps the shading of what it crosses)
            (ax, ay), (bx, by), d = self.absent_kind[1], self.absent_kind[2], self.absent_kind[3]
            L = math.hypot(bx - ax, by - ay)
            nx, ny = -(by - ay) / L, (bx - ax) / L
            h, w = self.shape
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            fill = np.zeros_like(src)
            for sgn in (1, -1):
                coords = [yy + sgn * d * ny, xx + sgn * d * nx]
                for c in range(3):
                    fill[..., c] += 0.5 * ndi.map_coordinates(src[..., c], coords, order=1, mode="nearest")
            self.absent = np.where(m[..., None] > 0, fill, src)
        else:
            raise ValueError(self.absent_kind)

    # -- animation ------------------------------------------------------------
    def progress(self, t):
        if t <= self.t0:
            return 0.0
        if t >= self.t1:
            return 1.0
        return float(smooth((t - self.t0) / (self.t1 - self.t0)))

    def weight(self, t):
        """Scalar in [0,1] or (h,w) field."""
        p = self.progress(t)
        if self.anim[0] == "fade" or p in (0.0, 1.0):
            return p
        s = self.soft
        return smooth((p * (1 + s) - self.u) / s)

    def src_at(self, t):
        return self.src


class Bar(El):
    """Score bar: light track with a dark pill that fills from the left."""

    def __init__(self, name, rect, fade, fill, track, dark_x1, total_of=None):
        super().__init__(name, rect, ("fade",) + tuple(fade), absent="gray")
        self.fill_t = fill          # (t0, t1) or None (driven by total_of)
        self.track_x = track        # (x0, x1) of the light track in image px
        self.dark_x1 = dark_x1      # right end of the dark pill in image px
        self.total_of = total_of    # list of Bars whose fill this bar sums

    def set_src(self, src):
        super().set_src(src)
        sub = self.src
        lum = sub.mean(2)
        x0 = self.rect[0]
        tx0, tx1 = self.track_x[0] - x0, self.track_x[1] - x0
        self.tx0, self.tx1 = tx0, tx1
        self.dw = self.dark_x1 - self.track_x[0]       # dark pill width (px)
        matte_track = np.clip((GRAY - lum) / (GRAY - 222.0), 0, 1)
        matte_track = np.maximum(matte_track, np.clip((222.0 - lum) / (222.0 - 57.0), 0, 1))
        matte_track[:, :tx0] = 0
        matte_track[:, tx1 + 2:] = 0
        self.track_img = GRAY + (222.0 - GRAY) * matte_track[..., None]
        md = np.clip((222.0 - lum) / (222.0 - 57.0), 0, 1)
        md[:, :tx0] = 0
        md[:, tx0 + self.dw + 2:] = 0
        self.matte_dark = md
        self.r = min(self.dw // 2, (self.rect[3] - self.rect[1]) // 2)
        self._cache = {}

    def fill_frac(self, t):
        if self.total_of is not None:
            num = sum(b.fill_frac(t) * b.dw for b in self.total_of)
            den = sum(b.dw for b in self.total_of)
            return num / den
        t0, t1 = self.fill_t
        if t <= t0:
            return 0.0
        if t >= t1:
            return 1.0
        return float(smooth((t - t0) / (t1 - t0)))

    def src_at(self, t):
        f = self.fill_frac(t)
        if f >= 1.0:
            return self.src
        wpx = int(round(f * self.dw))
        if wpx in self._cache:
            return self._cache[wpx]
        md = self.matte_dark
        m = np.zeros_like(md)
        if wpx > 0:
            r = self.r
            a = max(wpx - r, 0)
            m[:, self.tx0:self.tx0 + a] = md[:, self.tx0:self.tx0 + a]
            # right cap, taken from the real pill's right end
            cap_w = wpx - a
            src_c0 = self.tx0 + self.dw - cap_w
            m[:, self.tx0 + a:self.tx0 + wpx] = md[:, src_c0:src_c0 + cap_w]
        img = self.track_img * (1 - m[..., None]) + 57.0 * m[..., None]
        self._cache[wpx] = img
        return img


# ----------------------------------------------------------------------------- schedule

def build_elements():
    """Element list in paint order (= chronological order). Times in 'natural'
    seconds; they are rescaled so that the last one ends at CONTENT_END."""
    E = []

    def fade(name, rect, t0, t1, **kw):
        E.append(El(name, rect, ("fade", t0, t1), **kw))

    def wipe(name, rect, t0, t1, d, **kw):
        E.append(El(name, rect, ("wipe", t0, t1, d), **kw))

    # ---------------- left panel: Pose Refinement and Scoring
    fade("cand_box", (34, 88, 254, 368), 0.00, 0.50)
    fade("cand_robot", (40, 144, 248, 356), 0.30, 0.80, absent="gray")
    fade("refiner_pill", (252, 156, 430, 228), 0.80, 1.20)
    wipe("corr_arrow", (252, 226, 430, 256), 1.10, 1.60, "lr")
    fade("corr_text", (268, 250, 412, 332), 1.35, 1.75)
    fade("ref_box", (426, 88, 646, 368), 1.50, 1.90)
    # sprite travels 1.70-2.80, cross-fades into the refined robot 2.80-3.20
    fade("ref_robot", (432, 144, 640, 356), 2.80, 3.20, absent="gray")
    wipe("Ti_arrow", (664, 192, 736, 252), 3.20, 3.60, "lr")
    wipe("down_arrow", (522, 367, 550, 399), 3.30, 3.65, "tb")
    fade("score_box", (34, 395, 646, 600), 3.55, 3.95)
    fade("geo_pill", (50, 412, 334, 491), 3.75, 4.15, absent="gray")
    fade("learn_pill", (50, 505, 334, 582), 3.90, 4.30, absent="gray")
    wipe("geo_arrow", (334, 440, 368, 464), 4.10, 4.40, "lr", absent="gray")
    wipe("learn_arrow", (334, 532, 368, 556), 4.25, 4.55, "lr", absent="gray")
    fade("c_geom", (370, 426, 464, 482), 4.30, 4.60, absent="gray")
    fade("c_learn", (370, 517, 464, 575), 4.45, 4.75, absent="gray")
    fade("bracket", (462, 438, 498, 552), 4.65, 4.95, absent="gray")
    fade("score_text", (518, 450, 624, 487), 4.75, 5.05, absent="gray")
    wipe("score_line", (494, 489, 738, 512), 4.95, 5.45, "lr", key="dark", absent="inpaint", soft=0.15)
    fade("cit_label", (672, 458, 738, 489), 5.25, 5.55)
    fade("legend", (96, 616, 596, 658), 5.30, 5.80)

    # ---------------- middle panel: Cross-Configuration Verification
    fade("sample_pill", (756, 102, 1108, 170), 5.80, 6.25)
    # candidate cloud (robot + camera frusta on the sampling grid): soft left-to-right reveal
    wipe("cloud", (760, 212, 1090, 516), 6.05, 7.35, "lr", soft=0.5)
    fade("T1", (1090, 244, 1150, 336), 7.35, 7.75, key="nonwhite", absent="white", dilate=2)
    fade("T2", (1090, 392, 1156, 545), 7.50, 7.90, key="nonwhite", absent="white", dilate=2)
    fade("time_text", (1314, 104, 1388, 134), 7.70, 8.05)
    wipe("axis1", (1388, 106, 1935, 132), 7.90, 9.10, "lr", soft=0.08)
    fade("tl_q1", (1390, 62, 1476, 106), 8.00, 8.35)
    fade("tl_q2", (1544, 62, 1632, 106), 8.30, 8.65)
    fade("tl_dots", (1678, 70, 1725, 100), 8.55, 8.85)
    fade("tl_qt", (1775, 62, 1854, 106), 8.75, 9.10)
    fade("row1_box", (1156, 141, 2064, 388), 9.00, 9.45)
    fade("row2_box", (1161, 405, 2059, 643), 9.10, 9.55)
    fade("eq_r1", (1326, 338, 1362, 366), 9.25, 9.55, absent="gray")
    fade("eq_r2", (1326, 598, 1362, 626), 9.35, 9.65, absent="gray")
    # columns: robots fade, then bars fill; totals grow with the sum
    cols = [  # name, x-range of robot rect, bar track (x0,x1), dark right end (row1, row2), timings
        ("c1", (1364, 1512), (1378, 1486), (1449, 1478), 9.45, 9.85, 9.80, 10.50),
        ("c2", (1514, 1674), (1534, 1642), (1573, 1631), 10.35, 10.75, 10.70, 11.40),
        ("ct", (1746, 1886), (1760, 1868), (1777, 1859), 11.40, 11.80, 11.75, 12.45),
    ]
    bars = {1: [], 2: []}
    for name, (rx0, rx1), (tx0, tx1), (d1, d2), f0, f1, b0, b1 in cols:
        fade(name + "_r1", (rx0, 147, rx1, 336), f0, f1, absent="gray")
        fade(name + "_r2", (rx0, 408, rx1, 596), f0, f1, absent="gray")
        for row, dx1, (y0, y1) in ((1, d1, (338, 366)), (2, d2, (598, 626))):
            b = Bar(f"{name}_bar{row}", (tx0 - 6, y0, tx1 + 6, y1), (f0, f1), (b0, b1), (tx0, tx1), dx1)
            bars[row].append(b)
            E.append(b)
    for row, (y0, y1), dx1 in ((1, (338, 366), 1234), (2, (598, 626), 1305)):
        E.append(Bar(f"total_bar{row}", (1178, y0, 1322, y1), (9.25 + 0.1 * (row - 1), 9.55 + 0.1 * (row - 1)),
                     None, (1184, 1316), dx1, total_of=bars[row]))
    for row, (y0, y1) in ((1, (338, 366)), (2, (598, 626))):
        fade(f"plus1_r{row}", (1494, y0, 1526, y1), 10.40, 10.70, absent="gray")
        fade(f"plus2_r{row}", (1650, y0, 1682, y1), 11.30, 11.60, absent="gray")
        fade(f"bdots_r{row}", (1684, y0, 1719, y1), 11.45, 11.75, absent="gray")
        fade(f"plus3_r{row}", (1720, y0, 1752, y1), 11.45, 11.75, absent="gray")
    fade("rdots_r1", (1676, 228, 1727, 262), 11.30, 11.60, absent="gray")
    fade("rdots_r2", (1676, 490, 1727, 518), 11.30, 11.60, absent="gray")
    wipe("ring", (1150, 396, 2070, 652), 12.55, 13.15, "ring", key="blue", absent="inpaint", dilate=2, soft=0.08,
         snap=246)
    fade("select_box", (756, 528, 1108, 636), 12.60, 13.05)
    wipe("That_arrow", (2082, 466, 2158, 542), 13.05, 13.45, "lr")

    # ---------------- right panel: Active Configuration Selection
    fade("arm_scene", (2186, 100, 2472, 428), 13.45, 13.95)
    fade("hist_box", (2172, 456, 2334, 660), 13.75, 14.15)
    fade("depth_box", (2348, 456, 2512, 660), 13.90, 14.30)
    fade("est_box", (2526, 456, 2690, 660), 14.05, 14.45)
    fade("bracket_r", (2178, 438, 2682, 458), 14.35, 14.65)
    fade("state_label", (2466, 404, 2582, 439), 14.50, 14.80)
    wipe("state_arrow", (2582, 398, 2606, 439), 14.50, 14.80, "bt")
    fade("policy", (2500, 322, 2684, 398), 14.75, 15.15)
    wipe("v_arrow", (2584, 143, 2600, 338), 15.10, 15.60, "bt", key="green", absent="inpaint", soft=0.12, dilate=2)
    wipe("h_arrow", (2276, 135, 2600, 147), 15.55, 16.15, "rl", soft=0.08)
    fade("h_head", (2276, 129, 2306, 152), 16.00, 16.20)   # arrowhead is taller than the line
    fade("nc_label", (2380, 102, 2660, 135), 15.80, 16.20)
    fade("ghost", (2190, 102, 2278, 202), 16.15, 16.60, key="ghost", absent="inpaint", fill_holes=True, dilate=2)
    rseg = (2232, 176, 2348, 246)
    A, Bp = (2340, 237.1), (2240, 183.8)
    wipe("seg", rseg, 16.40, 16.90, ("line", A, Bp), mask=band_mask(rseg, A, Bp, 3.5),
         absent=("lineinpaint", A, Bp, 5.0), dilate=0, soft=0.3)
    wipe("qt1_arrow", (2082, 198, 2158, 252), 16.80, 17.20, "rl")
    wipe("axis2", (1935, 106, 2068, 132), 17.15, 17.55, "lr", soft=0.15)
    fade("tl_green", (1875, 60, 2050, 106), 17.35, 17.75)
    fade("gcol_r1", (1886, 147, 2044, 336), 17.60, 18.20, absent="gray")
    fade("gcol_r2", (1886, 408, 2044, 596), 17.60, 18.20, absent="gray")
    for row, (y0, y1) in ((1, (338, 366)), (2, (598, 626))):
        fade(f"gplus_r{row}", (1876, y0, 1908, y1), 17.60, 18.20, absent="gray")
        fade(f"gtrack_r{row}", (1910, y0, 2028, y1), 17.60, 18.20, absent="gray")

    # rescale natural times -> [0, CONTENT_END]
    t_end = max(e.t1 for e in E)
    s = CONTENT_END / t_end
    for e in E:
        e.t0, e.t1 = e.t0 * s, e.t1 * s
        if isinstance(e, Bar) and e.fill_t is not None:
            e.fill_t = (e.fill_t[0] * s, e.fill_t[1] * s)
    return E, s


# ----------------------------------------------------------------------------- scene

class Scene:
    def __init__(self, B):
        self.B = B
        self.H, self.W = B.shape[:2]
        self.E, self.scale = build_elements()
        for e in self.E:
            e.build_mask(B)
        self.byname = {e.name: e for e in self.E}
        # Reverse pass: remove elements latest-first. When element e is reached the
        # canvas holds the figure with everything later than e absent, which is
        # exactly e's source image; its absent image is computed from that state.
        plate = B.copy()
        for e in reversed(self.E):
            x0, y0, x1, y1 = e.rect
            e.set_src(plate[y0:y1, x0:x1])
            m = e.mask[..., None]
            plate[y0:y1, x0:x1] = e.src * (1 - m) + e.absent * m
        self.plate = plate
        # travelling sprite: candidate robot copy
        s = self.scale
        self.sp_t0, self.sp_t1, self.sp_t2 = 1.70 * s, 2.80 * s, 3.20 * s
        self.sp_dx = 392.0
        cr = self.byname["cand_robot"].rect
        sub = B[cr[1]:cr[3], cr[0]:cr[2]]
        alpha = np.clip(np.abs(sub - GRAY).max(2) / 30.0, 0, 1).astype(np.float32)
        alpha = ndi.gaussian_filter(alpha, 0.5)
        self.sp_rect = cr
        self.sp_alpha = alpha
        self.sp_prem = sub - GRAY * (1 - alpha[..., None])  # premultiplied over gray key
        # things the sprite passes behind
        self.over = []
        for n in ("refiner_pill", "corr_arrow", "corr_text"):
            e = self.byname[n]
            m = np.abs(e.src - WHITE).max(2) > 18
            if n == "refiner_pill":
                m = ndi.binary_fill_holes(m)
            m = ndi.binary_dilation(m, iterations=1).astype(np.float32)
            self.over.append((e, ndi.gaussian_filter(m, 0.6)))

    def render(self, t):
        if t >= CONTENT_END:
            return self.B
        F = self.plate.copy()
        for e in self.E:
            w = e.weight(t)
            if np.isscalar(w):
                if w <= 0:
                    continue
                x0, y0, x1, y1 = e.rect
                sub = F[y0:y1, x0:x1]
                if w >= 1:
                    sub[...] = e.src_at(t)
                else:
                    sub *= (1 - w)
                    sub += w * e.src_at(t)
            else:
                x0, y0, x1, y1 = e.rect
                sub = F[y0:y1, x0:x1]
                w3 = w[..., None]
                sub[...] = sub * (1 - w3) + e.src_at(t) * w3
        # sprite
        if self.sp_t0 <= t < self.sp_t2:
            before = F.copy()
            u = ease_io((t - self.sp_t0) / (self.sp_t1 - self.sp_t0))
            dx = self.sp_dx * u
            k = 1.0 if t < self.sp_t1 else 1.0 - float(smooth((t - self.sp_t1) / (self.sp_t2 - self.sp_t1)))
            ix, fx = int(math.floor(dx)), dx - math.floor(dx)
            a = ndi.shift(self.sp_alpha, (0, fx), order=1, mode="constant", cval=0.0)
            p = ndi.shift(self.sp_prem, (0, fx, 0), order=1, mode="constant", cval=0.0)
            x0, y0, x1, y1 = self.sp_rect
            x0, x1 = x0 + ix, x1 + ix
            sub = F[y0:y1, x0:x1]
            sub[...] = sub * (1 - k * a[..., None]) + k * p
            for e, m in self.over:
                ex0, ey0, ex1, ey1 = e.rect
                m3 = m[..., None]
                F[ey0:ey1, ex0:ex1] = F[ey0:ey1, ex0:ex1] * (1 - m3) + before[ey0:ey1, ex0:ex1] * m3
        return F

    def frame(self, i):
        """Frame i as uint8 (handles hold and the loop-closing fade)."""
        t = i / FPS
        if t >= HOLD_END:
            i0 = int(round(HOLD_END * FPS))
            n = NFRAMES - i0
            a = 1.0 - float(smooth((i - i0 + 1) / (n + 1)))
            F = self.plate * (1 - a) + self.B * a
        elif t >= CONTENT_END:
            return self.Bu8
        else:
            F = self.render(t)
        return np.clip(F + 0.5, 0, 255).astype(np.uint8)


_SCENE = None


def _init():
    global _SCENE
    B = np.asarray(Image.open(SRC_PNG).convert("RGB")).astype(np.float32)
    _SCENE = Scene(B)
    _SCENE.Bu8 = np.asarray(Image.open(SRC_PNG).convert("RGB"))
    return _SCENE


def _render_chunk(args):
    idxs, outdir = args
    sc = _SCENE
    for i in idxs:
        Image.fromarray(sc.frame(i)).save(os.path.join(outdir, f"{i:04d}.png"), compress_level=1)
    return len(idxs)


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="store_true", help="render all frames and encode the MP4")
    ap.add_argument("--keyframes", action="store_true", help="render keyframe stills")
    ap.add_argument("--debug-rects", action="store_true", help="write an overlay of all element rects")
    ap.add_argument("--stills", type=float, nargs="*", help="render stills at these times (s)")
    ap.add_argument("--frames-dir", default=os.environ.get("FIG2_FRAMES", os.path.join(HERE, "_frames")))
    ap.add_argument("--out", default=OUT_MP4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--crf", type=int, default=14)
    ap.add_argument("--keyframe-times", type=float, nargs=5, default=None)
    args = ap.parse_args()

    sc = _init()
    print(f"{len(sc.E)} elements, time scale {sc.scale:.3f}, {NFRAMES} frames", file=sys.stderr)

    if args.debug_rects:
        im = Image.fromarray(sc.Bu8.copy())
        dr = ImageDraw.Draw(im)
        for e in sc.E:
            x0, y0, x1, y1 = e.rect
            dr.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(255, 0, 0))
            dr.text((x0 + 2, y0 + 1), e.name, fill=(200, 0, 0))
        im.save(os.path.join(args.frames_dir if os.path.isdir(args.frames_dir) else HERE, "debug_rects.png"))
        Image.fromarray(np.clip(sc.plate + 0.5, 0, 255).astype(np.uint8)).save(
            os.path.join(args.frames_dir if os.path.isdir(args.frames_dir) else HERE, "debug_plate.png"))

    if args.stills:
        os.makedirs(args.frames_dir, exist_ok=True)
        for t in args.stills:
            Image.fromarray(sc.frame(int(round(t * FPS)))).save(os.path.join(args.frames_dir, f"still_{t:05.2f}.png"))

    if args.keyframes:
        kd = os.path.join(HERE, "keyframes")
        os.makedirs(kd, exist_ok=True)
        times = args.keyframe_times or [1.9, 7.0, 10.3, 11.7, 15.3]
        for k, t in enumerate(times, 1):
            Image.fromarray(sc.frame(int(round(t * FPS)))).save(os.path.join(kd, f"keyframe_{k}_t{t:04.1f}s.png"))
        print("keyframes written to", kd, file=sys.stderr)

    if args.video:
        import multiprocessing as mp
        fd = args.frames_dir
        if os.path.isdir(fd):
            shutil.rmtree(fd)
        os.makedirs(fd)
        idx = list(range(NFRAMES))
        chunks = [(idx[i::args.workers * 4], fd) for i in range(args.workers * 4)]
        with mp.get_context("fork").Pool(args.workers) as pool:
            done = 0
            for n in pool.imap_unordered(_render_chunk, chunks):
                done += n
                print(f"\r{done}/{NFRAMES} frames", end="", file=sys.stderr)
        print(file=sys.stderr)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", os.path.join(fd, "%04d.png"),
               "-c:v", "libx264", "-preset", "slow", "-crf", str(args.crf), "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", "-an", "-r", str(FPS), args.out]
        print(" ".join(cmd), file=sys.stderr)
        subprocess.check_call(cmd)
        print("wrote", args.out, os.path.getsize(args.out) / 1e6, "MB", file=sys.stderr)


if __name__ == "__main__":
    main()
