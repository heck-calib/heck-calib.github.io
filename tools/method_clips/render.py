#!/usr/bin/env python3
"""Compose and encode the four Method loops from an instrumented HECK dump."""
import argparse
import functools
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from depth_points import sample_spatial

W, H, FPS = 1280, 720, 24
WHITE = '#ffffff'
BG = '#faf9fb'
PANEL = '#f4f4f4'
EDGE = '#e7e2e9'
DARK = '#393939'
PURPLE = '#995bc6'
VIOLET = '#643c81'
LIGHT = '#c9ace9'
PALE = '#ece0f4'
BLUE = '#5d99cf'
BLUE_DARK = '#2c577d'
BLUE_LIGHT = '#e0edf8'
BEIGE = '#e5dac6'
BEIGE_DARK = '#5f513d'
OBSERVED = '#995bc6'
OBSERVED_DARK = '#793fa5'
OBSERVED_PALE = '#cbb6dc'
INK = '#242127'
MUTED = '#57505d'
NEAR = '#f2f6fb'
FAR = '#48444e'
HOLE = '#312d37'
LANCZOS = Image.Resampling.LANCZOS
ROOT = Path(__file__).resolve().parents[2]


@functools.lru_cache
def font(size, bold=False):
    prefix = os.environ.get('METHOD_FONT_PREFIX', 'LiberationSans')
    return ImageFont.truetype(prefix + ('-Bold.ttf' if bold else '-Regular.ttf'), size)


def rgb(c):
    return np.array(ImageColor.getrgb(c), dtype=np.float32)


def smooth(v):
    v = np.clip(v, 0, 1)
    return float(v * v * (3 - 2 * v))


def lerp(a, b, u):
    return np.asarray(a) * (1 - u) + np.asarray(b) * u


def rr(im, box, radius=22, fill=PANEL, outline=None, width=2):
    ImageDraw.Draw(im).rounded_rectangle(tuple(box), radius, fill=fill, outline=outline, width=width)


def line(im, xy, fill, width=3):
    ImageDraw.Draw(im).line([tuple(c) for c in xy], fill=fill, width=width, joint='curve')


def disc(im, xy, radius, fill, outline=None, width=2):
    x, y = xy
    ImageDraw.Draw(im).ellipse((x-radius, y-radius, x+radius, y+radius), fill, outline, width)


def txt(im, xy, s, size=36, fill=INK, bold=False, anchor='lm'):
    ImageDraw.Draw(im).text(tuple(xy), str(s), fill=fill, font=font(size, bold), anchor=anchor)


def pill(im, xy, s, size=38, fill=DARK, ink=WHITE, centered=False):
    x, y = xy
    length = font(size, True).getlength(str(s))
    if centered:
        x -= (length + 38) / 2
    rr(im, (x, y-size*.68, x+length+38, y+size*.68), int(size*.66), fill)
    txt(im, (x+19, y), s, size, ink, True)


def arrow(im, a, b, color=VIOLET, width=4, tip=15):
    a, b = np.array(a), np.array(b)
    delta = b - a
    norm = np.linalg.norm(delta)
    if norm < 1:
        return
    delta = delta / norm
    cross = delta[::-1] * [1, -1]
    line(im, (a, b-delta*tip*.55), color, width)
    ImageDraw.Draw(im).polygon([tuple(b), tuple(b-delta*tip+cross*tip*.60), tuple(b-delta*tip-cross*tip*.60)], color)


def box_img(im, src, box, r=18):
    x0, y0, x1, y1 = map(int, box)
    size = (x1-x0, y1-y0)
    mask = Image.new('L', size, 0)
    rr(mask, (0, 0, size[0]-1, size[1]-1), r, 255)
    if src.mode == 'RGBA':
        layer = src.resize(size, LANCZOS)
        alpha = np.minimum(np.asarray(layer.getchannel('A')), np.asarray(mask))
        im.paste(layer, (x0, y0), Image.fromarray(alpha))
    else:
        im.paste(src.resize(size, LANCZOS), (x0, y0), mask)


def canvas():
    im = Image.new('RGB', (W, H), WHITE)
    rr(im, (2, 2, W-3, H-3), 26, BG, EDGE)
    return im


def palette(x, a, b):
    return np.clip(lerp(rgb(a), rgb(b), x[..., None]), 0, 255).astype(np.uint8)


def depth_image(d, mask=None, predicted=False, no_mask_color=False):
    d = np.nan_to_num(d, posinf=0., neginf=0.)
    z = np.clip((d-.41)/1.58, 0., 1.) ** .75
    im = palette(z, NEAR if not predicted else '#fff4df', FAR if not predicted else '#8a7960')
    im[d <= 0] = rgb(HOLE)
    if mask is not None and not no_mask_color:
        im = np.uint8(lerp(im, rgb(HOLE), .65))
        im[mask] = palette(z, '#e4cffa', '#8746ad')[mask]
    return Image.fromarray(im)


def roi_points(pts, xr, yr, aspect, pad=1.13, limits=None):
    """Padded common view of a set of 2D positions; fix aspect, stay in bounds."""
    px = np.asarray(pts).reshape(-1, 2)
    px = px[np.isfinite(px).all(1)]
    x0, y0 = np.quantile(px, [xr[0], yr[0]], axis=0).diagonal()
    x1, y1 = np.quantile(px, [xr[1], yr[1]], axis=0).diagonal()
    size = max(x1-x0, (y1-y0)*aspect) * pad
    if limits is not None:
        ww, hh = limits
        size = min(size, ww, hh*aspect)
    height = size / aspect
    cx, cy = (x0+x1)/2, (y0+y1)/2
    if limits is not None:
        cx = np.clip(cx, size/2, ww-size/2)
        cy = np.clip(cy, height/2, hh-height/2)
    return tuple(np.round([cx-size/2, cy-height/2, cx+size/2, cy+height/2]).astype(int))


def coords(mask):
    return np.column_stack(np.where(mask)[::-1])


def rect_to(px, box, dst):
    box, dst = np.asarray(box), np.asarray(dst)
    return (px-box[:2]) / (box[2:]-box[:2]) * (dst[2:]-dst[:2]) + dst[:2]


def subarr(img, box):
    return img[box[1]:box[3], box[0]:box[2]]


def depth_xyz(z, k, px):
    return np.c_[px, np.ones(len(px))] @ np.linalg.inv(k).T * z[:, None]


def project(xyz, k):
    uvw = xyz @ k.T
    with np.errstate(invalid='ignore', divide='ignore'):
        return uvw[..., :2] / uvw[..., 2:3]


def points(im, px, u, color, opacity=1., size=2.2, clip=None):
    if opacity <= .001:
        return
    if clip is None:
        clip = (0, 0, im.width, im.height)
    valid = np.isfinite(px).all(axis=1) & (px >= np.array(clip[:2])+size).all(1) & (px <= np.array(clip[2:])-size).all(1)
    px = px[valid]
    u = np.broadcast_to(u, valid.shape)[valid]
    if isinstance(color, str):
        c = np.broadcast_to(rgb(color), (len(px), 3))
    else:
        c = np.asarray(color)[valid]
    if not len(px):
        return
    layer = Image.new('RGBA', im.size)
    draw = ImageDraw.Draw(layer)
    for (x, y), a, v in zip(px, np.uint8(255*np.clip(u*opacity, 0, 1)), c.astype('uint8')):
        draw.ellipse((x-size, y-size, x+size, y+size), fill=(*v, a))
    im.paste(layer, mask=layer.getchannel('A'))


def mark(im, xy, color=VIOLET, r=14):
    disc(im, xy, r+7, None, LIGHT, 2)
    disc(im, xy, r, WHITE, color, 3)
    disc(im, xy, r*.46, color)


def swatch(im, xy, name, color, ink=INK, size=34):
    disc(im, xy, 8, color)
    txt(im, (xy[0]+20, xy[1]), name, size, ink, True)


def layer_over(img, dest, src, alpha=1):
    if alpha <= 0:
        return
    src = src.convert('RGBA')
    if alpha < 1:
        src.putalpha(src.getchannel('A').point(lambda v: round(v * alpha)))
    box_img(img, src, dest, r=0)


def alpha_bbox(png, pad=5):
    x0, y0, x1, y1 = png.getchannel('A').getbbox() or (0, 0, *png.size)
    return x0-pad, y0-pad, x1+pad, y1+pad


def contain(im, src, box, pad=0):
    x, y, r, b = box
    scale = min((r-x-2*pad)/src.width, (b-y-2*pad)/src.height)
    w, h = int(src.width*scale), int(src.height*scale)
    off = ((x+r-w)//2, (y+b-h)//2)
    layer_over(im, (*off, off[0]+w, off[1]+h), src)


def scene_view(im, box, start, end, title):
    rr(im, box, 23, PANEL, EDGE)
    pill(im, (box[0]+26, box[1]+44), title)
    return np.array((box[0]+start, box[1]+end, box[2]-start, box[3]-start))


def redact_depth(depth, boxes):
    shown = depth.copy()
    removed = np.zeros(shown.shape, dtype=bool)
    for frame, entries in boxes.items():
        frame = int(frame)
        for entry in entries:
            x0, y0, x1, y1 = entry['box']
            region = np.s_[frame, y0:y1, x0:x1]
            affected = np.isfinite(shown[region]) & (shown[region] > entry['min_depth_m'])
            removed[region] |= affected
            shown[region][affected] = 0
    return shown, removed


class Motion:
    def __init__(self, m, shown, removed, observed):
        raw = m['depth'][:3]
        self.box = m['change_box']
        self.center = m['change_center']
        self.K = m['K']
        self.pivot = project(self.center[None], self.K)[0]
        valid = np.isfinite(raw) & (raw > .15) & (raw < 6)
        valid_depth = np.where(valid, raw, np.inf)
        d = valid_depth.min(0)
        # Remove affected background pixels from public visualizations only;
        # they were not removed from the real replay or from the saved scores.
        affected = removed[:3].any(0)
        mask = self.mask = m['change_mask'] & ~affected
        y, x = np.where(mask)
        pts = np.c_[x, y]
        h, w = mask.shape
        self.roi = roi_points(pts, (.015,.985), (.012,.988), 1.13, 1.39, (w,h))
        self.gallery = [depth_image(z).crop(self.roi) for z in shown[:3]]
        self.swept = depth_image(np.where(np.isfinite(d) & ~affected,d,0), mask=mask).crop(self.roi)
        # max(valid depth) - min(valid depth) > τ is equivalent to the
        # union of |d_i - d_j| > τ over all three valid pairs. Morphological
        # cleanup of the union is already captured by the real motion mask.
        self.pairs = []
        for i, j in ((1, 0), (2, 0), (2, 1)):
            both = valid[i] & valid[j] & ~removed[i] & ~removed[j]
            delta = np.abs(np.where(both, raw[i], 0.) - np.where(both, raw[j], 0.))
            high = delta > .06
            colors = np.broadcast_to(rgb('#eeedf0'), (*delta.shape, 3)).astype(np.uint8).copy()
            colors[both] = rgb('#dbd8e0')
            colors[high] = palette(np.clip(delta/.67, 0, 1), '#c4a0db', VIOLET)[high]
            self.pairs.append(Image.fromarray(colors).crop(self.roi))
        combined = np.broadcast_to(rgb('#eeedf0'), (*mask.shape, 3)).astype(np.uint8).copy()
        combined[mask] = rgb(PURPLE)
        self.combined = Image.fromarray(combined).crop(self.roi)
        # Retain just the back-projection of the *actual* motion mask, using
        # the same nearest measured return (never add the static robot). Tag
        # the return using the component labels of the frame that supplied it.
        winner = valid_depth.argmin(0)[y, x]
        component = observed['init_components'][winner, y, x]
        xyz = depth_xyz(d[y, x], self.K, pts)
        rng = np.random.default_rng(7)
        fg, bg = np.flatnonzero(component > 0), np.flatnonzero(component == 0)
        robot = sample_spatial(xyz[fg], 2250, (.013, .010, .008, .006), rng)
        other = sample_spatial(xyz[bg], 950, (.022, .015, .01, .005), rng)
        choice = np.r_[fg[robot], bg[other]]
        self.p = pts[choice]
        self.xyz = xyz[choice]
        self.robot = component[choice] > 0

    def gallery_frame(self, active=0):
        im = canvas()
        pill(im, (32, 58), 'Depth frames')
        for j, x in enumerate([32, 443, 854]):
            box_img(im, self.gallery[j], (x, 145, x+394, 494))
            selected = j == active
            if selected:
                rr(im, (x-4, 141, x+398, 498), 22, None, PURPLE, 5)
            pill(im, (x+197, 546), f'Frame {j+1}', 40, VIOLET if selected else PANEL,
                 WHITE if selected else MUTED, True)
        line(im, ((180,632),(1100,632)), EDGE, 5)
        for j, x in enumerate([32, 443, 854]):
            disc(im, (x+197,632), 12 if j==active else 8, PURPLE if j==active else LIGHT)
        return im

    def pair_frames(self, x):
        im = canvas()
        pill(im, (32, 58), 'Depth differences', 40, PALE, VIOLET)
        for i, (a,b) in enumerate([(2,1),(3,1),(3,2)]):
            xx = 32+i*411
            t = smooth(x*4-i*.90)
            area = (xx, 145, xx+394, 494)
            box_img(im, Image.blend(Image.new('RGB', self.pairs[i].size, '#eeedf0'), self.pairs[i], t), area)
            if t > .03:
                pill(im, (xx+197, 547), f'|Frame {a} − {b}|', 40, DARK, WHITE, True)
        swatch(im, (449, 629), 'Change > 6 cm', PURPLE, VIOLET, 43)
        return im

    def combined_frame(self, x):
        im = canvas()
        pill(im, (32, 58), 'Moving-region mask', 40, PALE, VIOLET)
        area = (366, 117, 913, 601)
        box_img(im, self.combined, area)
        mark_phase = smooth((x-.40)/.6)
        if mark_phase > .02:
            c = tuple(lerp(rgb(PALE),rgb(VIOLET),mark_phase).astype('uint8'))
            self.draw_box(im,area,c)
            mark(im, rect_to(self.pivot,self.roi,area),c,12)
            pill(im,(640,653),'Box + center',39,DARK,WHITE,True)
        return im

    def draw_box(self, im, a, color):
        x0, y0 = rect_to(np.array(self.box[:2]), self.roi, a)
        x1, y1 = rect_to(np.array(self.box[2:]), self.roi, a)
        x0, x1 = max(x0,a[0]+5), min(x1,a[2]-5)
        y0, y1 = max(y0,a[1]+5), min(y1,a[3]-5)
        line(im, ((x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0)), color, 3)

    def project_frame(self, u):
        im = canvas()
        a = scene_view(im, (32,113,554,655), 22, 104, 'Depth change')
        b = scene_view(im, (601,113,1248,655), 22, 104, '3D center')
        pill(im, (32, 57), 'Back-project', 39, PALE, VIOLET)
        a[3] = a[1] + round((a[2]-a[0])/1.13)
        box_img(im, self.swept, a)
        self.draw_box(im,a,LIGHT)
        mark(im, rect_to(self.pivot,self.roi,a), VIOLET, 11)
        arrow(im, (561,390),(595,390), VIOLET, 4, 12)
        origin = np.array([925., 430.])
        angle = .68*u
        r = np.array([[math.cos(angle),.10*u,math.sin(angle)],[-.12*u,1.,.21*u]])
        p0 = (self.p - self.pivot) * .69 + origin
        p3 = (self.xyz - self.center) @ r.T * 510 + origin
        axorig = np.array([700., 600.])
        for end in (axorig + [72, -19], axorig + [0, -76], axorig + [-36, -25]):
            arrow(im, axorig, end, '#9a8da3', 2, 10)
        mark(im, origin, VIOLET)
        px = lerp(p0, p3, u)
        points(im, px[~self.robot], 1., OBSERVED_PALE, size=1.45, clip=b)
        lumin = np.clip((self.xyz[self.robot, 2]-.45)/.70, 0, 1)
        color = palette(lumin, OBSERVED_DARK, '#ad78d0')
        points(im, px[self.robot], 1., color, size=1.45, clip=b)
        return im

    def stages(self):
        return [self.gallery_frame(i) for i in range(3)] + [self.pair_frames, self.combined_frame,
                    lambda x:self.project_frame(smooth(x))]


def beige_robot(arr, alpha=1., lighter=False, outline=False):
    """Keep the render's shading; make the wrist silhouette read over light panels."""
    intensity = np.clip((arr[..., :3].mean(-1) - 74) / 172, 0, 1)
    colors = palette(intensity, '#83715a' if not lighter else '#95836d', '#efe4ce')
    mask = arr[..., 3] > 0
    if outline:
        edge = mask & ~cv2.erode(mask.astype('uint8'), np.ones((3, 3), 'uint8')).astype(bool)
        colors[edge] = lerp(colors[edge], rgb('#8c7b63'), .64).astype('uint8')
    return Image.fromarray(np.dstack([colors, (arr[..., 3] * alpha).astype('uint8')]))


class Candidates:
    def __init__(self, m, d, observed):
        self.dirs = m['views'][:, :3, 3].copy()
        self.dirs /= np.linalg.norm(self.dirs, axis=1, keepdims=True)
        self.demo = [beige_robot(a, outline=True) for a in d['demo']]
        self.n_views = len(d['view_ids'])
        self.selected = d['view_ids']
        self.rolls = d['roll_deg']
        self.total = len(m['initial'])
        self.rotations = len(m['rotation_grid'])
        self.translation_count = self.total // self.rotations
        k, shift = d['display_k'], d['shift']
        self.cloud = project(observed['robot'] + shift, k)
        self.center = project((m['change_center'] + shift)[None], k)[0]
        w, h = self.demo[0].size
        scene = (0, 0, w, h)
        self.back = Image.new('RGB',(w,h),'#f6f5f7')
        self.tiles = []
        for j,a in enumerate(d['pool']):
            tile = Image.new('RGB',(w,h),'#f9f8fa')
            p = beige_robot(a, lighter=j%2==1)
            tile.paste(p, mask=p.getchannel('A'))
            points(tile, self.cloud[::3], 1., '#a777c7', size=1.7, clip=scene)
            self.tiles.append(tile)

    def draw_sphere(self, im, chosen):
        cen, radius = np.array([250,298]), 108
        # Keep the sphere fixed, so the highlight reads as a sampled direction
        # rather than a change of the robot's joint configuration.
        cy, sy, cp, sp = math.cos(.46), math.sin(.46), .93, .368
        rotation = np.array([[cy, -sy, 0], [sp*sy, sp*cy, -cp], [cp*sy, cp*cy, sp]])
        theta = np.linspace(0, 2*np.pi, 143)
        for phi in [0, .45, -.45, .88, -.88]:
            loop = np.column_stack((np.sin(theta)*math.cos(phi), np.cos(theta)*math.cos(phi), np.repeat(math.sin(phi), len(theta))))
            line(im, (loop @ rotation.T)[:, :2] * radius + cen, '#dad0e0', 2)
        for lon in np.linspace(0,np.pi,6,endpoint=False)+.06:
            loop = np.column_stack((np.sin(theta)*math.cos(lon),np.sin(theta)*math.sin(lon),np.cos(theta)))
            line(im, (loop @ rotation.T)[:, :2] * radius + cen, '#e0d6e6', 2)
        disc(im, cen, radius, None, '#cbbdd5', 3)
        q = self.dirs @ rotation.T
        screen = q[:, :2] * radius + cen
        for uv, z in zip(screen, q[:,2]):
            disc(im, uv, 5, PURPLE if z >= 0 else '#c6b9cf', WHITE, 1)
        hit = screen[self.selected[chosen]]
        line(im,(cen,hit),VIOLET,3)
        disc(im,cen,6,VIOLET)
        disc(im,hit,14,WHITE,VIOLET,3)
        disc(im,hit,7,VIOLET)

    def draw_roll(self, im, degrees):
        center = np.array([250,548]); radius = 58
        disc(im,center,radius,None,'#d1bddf',3)
        for j in range(12):
            a = j*np.pi/6-np.pi/2
            disc(im,center+radius*np.array([np.cos(a),np.sin(a)]),5,PURPLE,WHITE,1)
        angle = np.radians(degrees)-np.pi/2
        endpoint = center + radius*np.array([np.cos(angle),np.sin(angle)])
        line(im,(center,endpoint),VIOLET,3)
        disc(im,endpoint,10,VIOLET,WHITE,2)
        disc(im,center,12,PALE,VIOLET,3)
        txt(im,(250,638),f'{degrees}°',38,VIOLET,True,'mm')

    def view_demo(self, chosen):
        im = canvas()
        pill(im,(32,55),'Sample rotations',43,PALE,VIOLET)
        rr(im,(32,112,464,677),22,PANEL,EDGE)
        rr(im,(518,112,1248,677),22,PANEL,EDGE)
        pill(im,(54,149),'Viewing direction',40)
        self.draw_sphere(im,chosen)
        line(im,((58,422),(438,422)),EDGE,3)
        pill(im,(54,458),'In-plane roll',40)
        self.draw_roll(im,self.rolls[chosen])
        pill(im,(545,149),'Centroid at 3D center',40)
        arrow(im,(477,343),(510,343),VIOLET,4,12)
        dest = (594,183,1173,628)
        # Matching coordinates for the selected mesh and observed points.
        shot = self.back.copy()
        mesh = self.demo[chosen]
        shot.paste(mesh,mask=mesh.getchannel('A'))
        mark(shot,self.center,VIOLET,10)
        points(shot, self.cloud, 1., OBSERVED, size=1.35)
        box_img(im,shot,dest)
        for j in range(self.n_views):
            disc(im,(825+j*30,652),8 if j==chosen else 5, VIOLET if j==chosen else LIGHT)
        return im

    def view_pool(self, x, stage):
        im = canvas()
        pill(im,(32,55),'Initial pool',43,PALE,VIOLET)
        n = len(self.tiles)//2
        for j,tile in enumerate(self.tiles):
            col = j % 6
            xx = 32+col*201+(col//2)*5
            yy = 105+(j//6)*164
            area = (xx,yy,xx+187,yy+148)
            rr(im,area,16,'#f6f4f8',EDGE)
            if j%2:
                u = smooth(smooth(x)*(n+2)-j//2) if stage == 1 else float(stage > 1)
            else:
                u = smooth(smooth(x)*(n+2)-j//2) if stage == 0 else 1.
            if u > 0:
                plate = Image.blend(Image.new('RGB',tile.size,'#f6f4f8'),tile,u)
                box_img(im,plate,area,15)
                rr(im,area,15,None,'#ded0e8',2)
        pill(im,(32,650),f'{self.rotations} orientations',43,DARK,WHITE)
        if stage >= 1:
            pill(im,(477,650),f'× {self.translation_count} translations',43,DARK,WHITE)
        if stage >= 2:
            pill(im,(882,650),f'= {self.total} candidates',43,VIOLET,WHITE)
        return im

    def stages(self):
        return [self.view_demo(j) for j in range(self.n_views)] + [lambda x:self.view_pool(x,0),
                lambda x:self.view_pool(x,1), self.view_pool(1.,2)]


class Refine:
    def __init__(self, m, r, cand, observed):
        self.m, self.r, self.cand = m, r, cand
        if r['geometry'].item() != 'FR3 + Robotiq 2F-85':
            raise ValueError('Regenerate refine_display.npz with the Robotiq rig')
        self.obs = m['depth'][0]
        self.renders = r['full_depth']
        self.pair_a = r['predicted']
        self.pair_b = r['observed']
        self.mesh_renders = r['predicted_rgba']
        detail = beige_robot(r['wrist_rgba'], outline=True)
        self.wrist_detail = detail.crop(alpha_bbox(detail))
        self.robot_uv = project(observed['robot'], m['K'])
        self.background_uv = project(observed['background'], m['K'])
        self.robot_z = observed['robot'][:, 2]
        self.it = r['iters']
        h, w = self.obs.shape
        pix = np.concatenate([coords(z > .001)[::24] for z in self.renders])
        self.roi = roi_points(np.r_[pix, self.robot_uv], (0.005,.995), (.004,.996), 1.34, 1.20, (w,h))
        self.obs_preview = depth_image(self.obs).crop(self.roi)
        self.pred = [depth_image(z, predicted=True).crop(self.roi) for z in self.renders]
        self.frame_ob = [depth_image(z) for z in self.pair_b]
        self.frame_pr = [depth_image(z, predicted=True) for z in self.pair_a]

    def inside_crop(self, j, xy):
        p = np.c_[xy, np.ones(len(xy))] @ self.r['crop_xf'][j].T
        uv = p[:, :2] / p[:, 2:]
        return ((uv >= -.5) & (uv < 159.5)).all(axis=1)

    def observed_points(self, im, j, area, scale=1.):
        # Composite measured robot dots over both the model and the background.
        # Reuse the same sampled points, clipping only to the crop.
        bg = self.background_uv[self.inside_crop(j, self.background_uv)]
        points(im, rect_to(bg, self.roi, area), 1., '#d2c4de', size=1.03*scale, clip=area)
        visible = self.inside_crop(j, self.robot_uv)
        shade = np.clip((self.robot_z[visible]-.46)/.48, 0, 1)
        color = palette(shade, OBSERVED_DARK, '#ad79d0')
        points(im, rect_to(self.robot_uv[visible], self.roi, area), 1., color,
               size=1.22*scale, clip=area)

    def wrist_inset(self, im):
        # The profile of the open jaws stays identifiable even in iterations
        # whose predicted depth sees the two fingers down the same ray.
        inset = (306, 198, 507, 374)
        rr(im, inset, 16, '#faf7f0', '#d9cbb8', 2)
        contain(im, self.wrist_detail, inset, 9)

    def predicted_points(self, im, j, area):
        # Quiet, purpose-made back-projection of the predicted crop for the
        # side-by-side shot. Iterations instead use a solid beige mesh render.
        px = coords(self.pair_a[j] > .001)
        rng = np.random.default_rng(17)
        px = px[rng.choice(len(px), min(650, len(px)), replace=False)]
        rays = np.c_[px, np.ones(len(px))] @ np.linalg.inv(self.r['crop_xf'][j]).T
        xy = rays[:, :2] / rays[:, 2:]
        points(im, rect_to(xy, self.roi, area), 1., '#c7b391', size=1.8, clip=area)

    def frame(self, j, crop=False, cloud=False):
        im = canvas()
        pill(im,(32,56), 'Refiner' if cloud else 'Render & compare', 40, PALE, VIOLET)
        rr(im, (32,113,545,675), 23, PANEL, EDGE)
        rr(im, (573,113,1248,675), 23, PANEL, EDGE)
        swatch(im,(62,153),'Predicted depth',BEIGE, BEIGE_DARK, 37)
        swatch(im,(62,424),'Observed depth',OBSERVED, VIOLET, 37)
        layouts = [(147,188,427,372),(147,457,427,641)]
        if crop:
            layouts = [(180,181,399,391),(180,449,399,661)]
        if cloud:
            layouts[0] = (62,181,281,391)
            self.wrist_inset(im)
        for n, co in enumerate(layouts):
            display = (self.frame_pr[j],self.frame_ob[j])[n] if crop else (self.pred[j],self.obs_preview)[n]
            box_img(im,display,co,12)
            if not crop:
                inv = np.linalg.inv(self.r['crop_xf'][j])
                pj = np.array([[0,0,1],[159,0,1],[159,159,1],[0,159,1],[0,0,1]]) @ inv.T
                pj = pj[:, :2] / pj[:,2:]
                out = rect_to(pj,self.roi,co)
                out = np.clip(out, np.array(co[:2])+3,np.array(co[2:])-3)
                line(im,out, LIGHT, 4)
        if cloud:
            pill(im,(597,154),f'Iteration {self.it[j]}', 40)
            dst = (600,209,1222,638)
            robot = subarr(self.mesh_renders[j], self.roi)
            box_img(im, beige_robot(robot, outline=True), dst, 12)
            for k in range(len(self.it)):
                x = 831+k*51
                if k > 0:
                    line(im,((x-51,646),(x,646)),EDGE,3)
                disc(im,(x,646),9 if k==j else 5,VIOLET if k<=j else LIGHT)
            self.observed_points(im, j, dst)
        else:
            pill(im,(597,154),'Crop' if not crop else 'Back-project',40)
            if not crop:
                dst = (596,220,1223,636)
                box_img(im, self.obs_preview, dst, 15)
                a = subarr(self.renders[j],self.roi)
                im_data = np.dstack([palette(np.clip((a-.43)/1.02,0,1), '#f6dec0','#b49a70'), ((a>0)*133).astype('uint8')])
                box_img(im, Image.fromarray(im_data),dst,15)
                inv=np.linalg.inv(self.r['crop_xf'][j]); p=np.array([[0,0,1],[159,0,1],[159,159,1],[0,159,1],[0,0,1]]) @ inv.T
                q=rect_to(p[:,:2]/p[:,2:],self.roi,dst)
                q=np.clip(q, np.array(dst[:2])+4,np.array(dst[2:])-4)
                line(im,q,LIGHT,5)
            else:
                # These columns are uniformly scaled from the same ROI.
                dest0 = (594,300,898,527)
                dest1 = (917,300,1223,528)
                self.predicted_points(im, j, dest0)
                self.observed_points(im, j, dest1, scale=.80)
                line(im,((908,246),(908,613)),EDGE,2)
        return im

    def retained(self, x):
        im = canvas()
        rr(im,(32,113,1248,672),23,PANEL,EDGE)
        pill(im,(32,55),'Keep the top candidates',39,PALE,VIOLET)
        thumbs = self.cand['refine_thumbs']
        keep = self.r['survive']
        for i, src in enumerate(thumbs):
            opacity = 1. if keep[i] else 1. - .89*smooth(x)
            img = beige_robot(src, alpha=opacity, outline=True)
            img = img.crop(alpha_bbox(Image.fromarray(src)))
            xx = 62+i*237
            rr(im,(xx,220,xx+209,542),20, WHITE, LIGHT if keep[i] else EDGE, 3)
            contain(im,img,(xx+8,241,xx+201,514),8)
            if x > .60 and keep[i]:
                disc(im,(xx+104,545),24,VIOLET,WHITE,2)
                line(im,((xx+93,545),(xx+101,553),(xx+116,536)),WHITE,3)
        pill(im,(640,620),f'{int(self.r["survivors"])} of {int(self.r["total"])} kept',41,DARK,WHITE,True)
        return im

    def stages(self):
        return [self.frame(0), self.frame(0,crop=True)] + [self.frame(j,crop=True,cloud=True) for j in range(len(self.it))] + [lambda x:self.retained(x)]


def exact_heatmap(pred, observed, residual, crop_pred, x, roi):
    # Warp the Robotiq display residuals back to the camera plane for shared
    # framing. Edge pixels that aren't compared remain a neutral silhouette.
    hh, ww = pred.shape
    back = np.linalg.inv(x)
    v = cv2.warpPerspective(np.nan_to_num(residual,nan=0.,posinf=0.,neginf=0.), back, (ww,hh), flags=cv2.INTER_NEAREST)
    valid = cv2.warpPerspective(np.isfinite(residual).astype('uint8'), back, (ww,hh), flags=cv2.INTER_NEAREST)>0
    cropped_mask = cv2.warpPerspective((crop_pred > .001).astype('uint8'), back, (ww,hh), flags=cv2.INTER_NEAREST)>0
    o = np.nan_to_num(observed, posinf=0., neginf=0.)
    a = palette(np.clip(o/2.25,0,1), '#d7d6df', '#f5f5f7')
    a[o<=0] = rgb('#e9e7ec')
    a[cropped_mask] = rgb('#a59eaa')
    u = np.clip(v / .095, 0, 1) ** .67
    a[valid] = palette(u, '#8cc7ef', '#922d6e')[valid]
    return Image.fromarray(subarr(a,roi))


class Score:
    def __init__(self, m, s, pool):
        if s['geometry'].item() != 'FR3 + Robotiq 2F-85':
            raise ValueError('Regenerate score_display.npz with the Robotiq rig')
        self.frames = s['frames']
        self.ids = s['ids']
        self.columns = s['score_columns']
        self.raw = np.stack([pool['geometric'][:,self.ids], pool['learned'][:,self.ids]])
        self.normal = np.stack([pool['geometric_z'][:,self.ids], pool['learned_z'][:,self.ids]])
        self.median = np.stack([pool['geometric_median'][self.ids], pool['learned_median'][self.ids]])
        self.h = []
        for t,i in enumerate(self.frames):
            ref = s['render'][t,1]
            h, w = ref.shape
            # Common image window based on both projected silhouettes, widened
            # to show disagreement without losing the recorded arm on mobile.
            px1 = coords(ref > .001)
            px0 = coords(s['render'][t,0] > .001)
            allpix = np.concatenate((px1,px0))
            box = roi_points(allpix, (.009,.991), (.008,.992), 1.35, 1.18, (w,h))
            ps = []
            for j in range(2):
                ps.append(exact_heatmap(s['render'][t,j], m['depth'][i], s['residual_crop'][t,j],
                                        s['crop_pred'][t,j], s['crop_xf'][t,j], box))
            self.h.append(ps)
        ev = int(pool['eligible'].sum())
        fused = pool['fused']
        order = np.lexsort((np.arange(len(fused)), -fused))
        ranks = np.argsort(order)+1
        self.ranks = np.stack([ev-np.rint(pool[key][self.ids]*(ev-1)).astype(int)
                               for key in ('geometric_rank','learned_rank')] + [ranks[self.ids]])

    def heatmaps(self, x):
        im = canvas()
        pill(im,(32,57),'Depth residual',40,PALE,VIOLET)
        x0, xw, y0 = 708, 219, 57
        txt(im,(x0-22,y0),'0',32,INK,True,'rm')
        for k in range(xw):
            c = palette(np.array([k/(xw-1)]), '#8cc7ef', '#922d6e')[0]
            line(im,((x0+k,y0-7),(x0+k,y0+7)),tuple(c),1)
        txt(im,(x0+xw+21,y0),'≥ 9.5 cm',32,INK,True)
        left, stride = 218, 345
        sel = min(2, int(x*3))
        for t,i in enumerate(self.frames):
            xx = left+t*stride
            pill(im,(xx+159,139),f'Frame {i+1}',38,VIOLET if sel==t else PANEL,
                 WHITE if sel==t else MUTED,True)
            for j, yy in enumerate([189,434]):
                box_img(im,self.h[t][j],(xx,yy,xx+317,yy+235),17)
                if sel == t:
                    rr(im,(xx-3,yy-3,xx+320,yy+238),21,None,LIGHT,5)
        pill(im,(113,303),'Pose A',37,PANEL,MUTED,True)
        pill(im,(113,556),'Pose B',37,PALE,VIOLET,True)
        return im

    def scores(self, stage):
        im = canvas()
        labels = ['Per-frame scores','Normalize per frame','Median across frames']
        pill(im,(32,57),labels[stage],40,PALE,VIOLET)
        entries = (self.raw if stage == 0 else self.normal)[:, self.columns]
        nr = entries.shape[1]
        lo = np.array([0., np.nanmin(self.raw[1])])
        hi = np.array([1.7, np.nanmax(self.raw[1]) + .05])
        if stage > 0:
            lo,hi = np.repeat(-8.,2), np.repeat(8.,2)
        x0, x1 = 320, 1090 if stage==2 else 1217
        dx = (x1-x0)/nr
        txt(im,(x0,130),'Frame',34,MUTED,True)
        for t in range(nr):
            xx=x0+(t+.5)*dx
            if stage == 2 and nr > 8 and t not in (0, nr-1):
                disc(im,(xx,186),4,'#c4b8cb')
            else:
                txt(im,(xx,186),str(self.columns[t]+1),36,MUTED,True,'mm')
        swatch(im,(520,127),'Geometric',BLUE,BLUE_DARK,33)
        swatch(im,(784,127),'Learned',PURPLE,VIOLET,33)
        for j,y0 in enumerate([219,444]):
            rr(im, (32,y0,1248,y0+200), 23, WHITE, LIGHT if j else EDGE, 3 if j else 2)
            pill(im,(165,y0+100),f'Pose {"B" if j else "A"}',38,PALE if j else PANEL,VIOLET if j else MUTED,True)
            for chan,col in enumerate([BLUE,PURPLE]):
                yy = y0+63+82*chan
                for t in range(nr):
                    xx = x0+(t+.5)*dx
                    v = entries[chan,t,j]
                    bg = BLUE_LIGHT if chan==0 else PALE
                    w = min(88,dx*.69)
                    rr(im,(xx-w/2,yy-28,xx+w/2,yy+29),9,bg if np.isfinite(v) else PANEL)
                    if not np.isfinite(v):
                        line(im,((xx-6,yy),(xx+6,yy)), '#cabfce', 2)
                        continue
                    if stage == 0:
                        height = 3+52*np.clip((v-lo[chan])/(hi[chan]-lo[chan]),0,1)
                        rr(im,(xx-w/2,yy+28-height,xx+w/2,yy+28),8,col)
                    else:
                        val = np.clip(v / 8, -1, 1) * 25
                        line(im,((xx-w/2,yy),(xx+w/2,yy)), '#b3a8bc', 1)
                        rr(im,(xx-w*.36,min(yy,yy-val)-1,xx+w*.36,max(yy,yy-val)+1),5,col)
                if stage==2:
                    v=self.median[chan,j]
                    vtxt = f'{v:+.1f}'
                    pill(im,(1165,yy),vtxt,31,BLUE_LIGHT if chan==0 else PALE,
                         BLUE_DARK if chan==0 else VIOLET,True)
        return im

    def ranking(self,x):
        im = canvas()
        pill(im,(32,57),'Rank fusion',40,PALE,VIOLET)
        for col,label in [(477,'Geometric'),(741,'Learned'),(1071,'Fused')]:
            txt(im,(col,151),label,41,INK,True,'mm')
        for j,y0 in enumerate([210,448]):
            # Show both actual standings before the lower-ranked pose fades.
            fading = .70*smooth((x-.28)/.56) if j==0 else 0
            base = lambda c: tuple(lerp(rgb(c),rgb(BG),fading).astype('uint8'))
            rr(im,(32,y0,1248,y0+203),25,base(PANEL if j==0 else PALE),
               base(EDGE if j==0 else LIGHT),3)
            pill(im,(171,y0+100),f'Pose {"B" if j else "A"}',43,base(VIOLET if j else DARK),WHITE,True)
            for k,(col,fill,ink) in enumerate([(477,BLUE_LIGHT,BLUE_DARK),(741,PALE,VIOLET),(1071,VIOLET,WHITE)]):
                pill(im,(col,y0+100),f'#{int(self.ranks[k,j])}',49,base(fill),base(ink),True)
            txt(im,(613,y0+101),'+',42,base(MUTED),True,'mm')
            arrow(im,(849,y0+102),(953,y0+102),base(MUTED),4,15)
            if j and x>.65:
                disc(im,(1172,y0+100),21,PURPLE,WHITE,2)
                line(im,((1163,y0+101),(1169,y0+107),(1182,y0+93)),WHITE,3)
        return im

    def stages(self):
        return [lambda x:self.heatmaps(x), self.scores(0), self.scores(1), self.scores(2), lambda x:self.ranking(x)]


# Single-scene fades: the outgoing shot reaches the paper background before
# the new shot and its labels appear. Adjacent orientation samples can cut
# directly because their marker, roll, and pose should switch together.
DURATIONS = {
    'motion': ([1.4,1.4,1.4,3.9,3.0,2.9], 2.4),
    'candidates': ([1.8]*6 + [2.3,1.7,1.4], 2.4),
    'refine': ([2.0,1.9,1.2,1.0,1.0,1.0,1.4,2.0], 2.4),
    'score': ([4.6,2.4,2.4,2.6,2.2], 2.4),
}
FADE = 12  # frames


def stage_transition(clip, j):
    return 0 if clip == 'candidates' and (j < 5 or j > 5) else FADE


def stage_starts(clip):
    holds, final = DURATIONS[clip]
    starts = [0]
    transitions = []
    for j,t in enumerate(holds[:-1]):
        n = stage_transition(clip,j)
        begin = starts[-1]+round(t*FPS)
        if n:
            transitions.append((begin, begin+n))
        starts.append(begin+n)
    rewind = starts[-1]+round(holds[-1]*FPS)+round(final*FPS)
    transitions.append((rewind, rewind+round(.9*FPS)))
    return starts, transitions


def stages_frames(clip, stages):
    def at(stage, x):
        return stage(x) if callable(stage) else stage

    empty = canvas()
    first = at(stages[0], 0.)
    holds, final = DURATIONS[clip]
    _, transitions = stage_starts(clip)
    for j, (stage, duration) in enumerate(zip(stages, holds, strict=True)):
        n = max(1, round(duration*FPS))
        for k in range(n):
            yield at(stage, k/max(1,n-1))
        if j < len(stages)-1:
            s0,s1 = at(stage,1.),at(stages[j+1],0.)
            frames = stage_transition(clip,j)
            for k in range(frames):
                half = frames//2
                if k < half:
                    yield Image.blend(s0, empty, smooth((k+1)/half))
                else:
                    yield Image.blend(empty, s1, smooth((k-half)/(frames-half)))
    end = at(stages[-1],1.)
    for _ in range(round(final*FPS)):
        yield end
    n=transitions[-1][1]-transitions[-1][0]
    for k in range(n):
        if k < n//2:
            yield Image.blend(end,empty,smooth((k+1)/(n//2)))
        else:
            yield Image.blend(empty,first,smooth((k+1-n//2)/(n-n//2)))
    for _ in range(2):
        yield first


def get_ffmpeg(cli):
    path = cli or shutil.which('ffmpeg')
    if path:
        return str(path)
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise SystemExit('Set --ffmpeg or install FFmpeg/imageio-ffmpeg') from exc


def encode(path, sequence, ffmpeg):
    cmd = [ffmpeg, '-y', '-v','error','-threads','3','-f','rawvideo','-pix_fmt','rgb24',
           '-s',f'{W}x{H}','-r',str(FPS),'-i','-','-an','-c:v','libx264',
           '-preset','medium','-crf','19','-g','48','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        count = 0
        for frame in sequence:
            proc.stdin.write(frame.tobytes())
            count+=1
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f'FFmpeg failed: {path}')
    return count


def review(path, count, ffmpeg, out):
    desired = np.rint(np.linspace(0, count - 1 - round(.9*FPS),6)).astype(int)
    _, boundaries = stage_starts(path.stem)
    # First, neutral midpoint, and incoming frame from each actual transition.
    transition_samples = [(a, (a+b)//2-1, b-1) for a,b in boundaries]
    indices = sorted(set([*desired, count-1, *(k for row in transition_samples for k in row)]))
    filt = '+'.join(rf'eq(n\,{i})' for i in indices)
    data = subprocess.check_output([ffmpeg,'-v','error','-i',str(path),'-vf',f'select={filt}',
                                    '-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','-'])
    frames = np.frombuffer(data,dtype=np.uint8).reshape((-1,H,W,3))
    assert len(frames)==len(indices), f'Missing decoded frames for {path.name}'
    decoded = dict(zip(indices, frames, strict=True))
    # These are the encoded/decoded frames, not frames from the compositor.
    sheet = Image.new('RGB',(1008,607),WHITE)
    for j,idx in enumerate(desired):
        f = decoded[idx]
        x,y=12+498*(j%2),12+197*(j//2)
        sheet.paste(Image.fromarray(f).resize((322,181),LANCZOS),(x,y))
        txt(sheet,(x+334,y+35),path.stem,22,INK,True)
        txt(sheet,(x+334,y+66),f'{idx/FPS:.2f} s',22,MUTED)
    sheet.save(out / f'{path.stem}-contact.jpg',quality=94)
    trans = Image.new('RGB',(999,216*len(transition_samples)),WHITE)
    for i,row in enumerate(transition_samples):
        for j,idx in enumerate(row):
            x, y = 9+330*j, 7+216*i
            trans.paste(Image.fromarray(decoded[idx]).resize((316,178),LANCZOS), (x,y))
            txt(trans,(x+5,y+192),f'{idx/FPS:.2f} s',20,MUTED)
    trans.save(out/f'{path.stem}-transitions.jpg',quality=93)
    Image.fromarray(frames[0]).save(out / f'{path.stem}-first.jpg',quality=93)
    Image.fromarray(frames[-1]).save(out / f'{path.stem}-last.jpg',quality=93)
    a,b=frames[[0,-1]].astype(np.int16)
    error = abs(a-b).mean()
    if error > 1.5:
        raise RuntimeError(f'Visible loop discontinuity in {path.stem}: RGB MAE {error:.3f}')
    if path.stat().st_size > 6_000_000:
        raise RuntimeError(f'{path.name} exceeds 6 MB')
    return dict(bytes=path.stat().st_size,frames=count,seconds=count/FPS,first_last_mae=float(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dump', type=Path)
    parser.add_argument('review', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT/'static/videos/method')
    parser.add_argument('--ffmpeg')
    parser.add_argument('--display-redactions', type=Path, help='optional depth-only display masking, JSON')
    parser.add_argument('--clip', choices=tuple(DURATIONS), action='append')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    args.review.mkdir(parents=True,exist_ok=True)
    ffmpeg=get_ffmpeg(args.ffmpeg)
    dump=args.dump
    motion = np.load(dump/'motion.npz')
    redactions=json.loads(args.display_redactions.read_text()) if args.display_redactions else {}
    shown, affected=redact_depth(motion['depth'],redactions)
    observed = np.load(dump/'observed_display.npz')
    m=Motion(motion,shown,affected,observed)
    c=np.load(dump/'candidates_display.npz')
    score=np.load(dump/'score_display.npz')
    models = {
        'motion':m,
        'candidates':Candidates(motion,c,observed),
        'refine':Refine(motion,np.load(dump/'refine_display.npz'),c,observed),
        'score':Score(motion,score,np.load(dump/f'pool_{int(score["step"]):02}.npz')),
    }
    posters = {'motion':(5,1), 'candidates':(8,1), 'refine':(6,1), 'score':(0,1)}
    report={}
    for name,model in models.items():
        if not args.clip or name in args.clip:
            stages=model.stages()
            path=args.out/f'{name}.mp4'
            count=encode(path,stages_frames(name,stages),ffmpeg)
            report[name]=review(path,count,ffmpeg,args.review)
            j,v=posters[name]; poster=stages[j](v) if callable(stages[j]) else stages[j]
            poster.save(args.out/f'{name}.jpg',quality=91,optimize=True)
            print(name, report[name], flush=True)
    (args.review/'clips.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
