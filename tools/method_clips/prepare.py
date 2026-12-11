#!/usr/bin/env python3
"""Select readable examples from a complete HECK dump and render display passes.

Display raster calls use the recorded joints and candidate poses with the
FR3 + Robotiq rig. These calls aren't fed back to the estimator.
"""
import argparse
import json
from pathlib import Path

import kornia.geometry.transform as kt
import numpy as np
import nvdiffrast.torch as dr
import torch
import trimesh
from scipy.spatial.transform import Rotation

from depthcalib.crop_clamped import compute_crop_window_tf_batch_protocol
from depthcalib.fp_utils import make_mesh_tensors, nvdiffrast_render
from depthcalib.mesh_from_qpos import MeshComputer, ROBOT_PRESETS

from depth_points import classify, sample_measured


def poses_t(x):
    return torch.as_tensor(np.asarray(x, np.float32), device='cuda')


def color8(rgb, depth):
    return np.concatenate([np.uint8(np.clip(rgb, 0, 1) * 255),
                           (np.asarray(depth) > 0)[..., None].astype(np.uint8) * 255], axis=-1)


def far_sample(rotations, first, n):
    best = np.full(len(rotations), np.inf)
    selected = []
    for _ in range(n):
        selected.append(first)
        distance = Rotation.from_matrix(rotations @ rotations[first].T).magnitude()
        best = np.minimum(best, distance)
        best[selected] = -1
        first = int(np.argmax(best))
    return np.array(selected)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dump', type=Path)
    p.add_argument('scene_mesh', type=Path)
    p.add_argument('--table-z', type=float, default=-.037, help='table height in robot-base metres')
    p.add_argument('--score-step', type=int, help='1-based replay update to illustrate; default: latest with leader adopted')
    a = p.parse_args()
    d = np.load(a.dump / 'motion.npz')
    meta = json.loads((a.dump / 'episode.json').read_text())
    H, W = d['depth'].shape[1:]
    K = d['K']
    # Only for retaining the original example selection; never rasterized here.
    selection_mesh = MeshComputer(ROBOT_PRESETS['panda_hand'][0])
    gl = dr.RasterizeCudaContext()
    diameter = meta['mesh_diameter']
    frame0 = np.load(a.dump / 'pool_01.npz')
    steps = np.load(a.dump / 'iterations.npy')
    full = frame0['poses']
    saved = frame0['retained']
    display = np.load(a.scene_mesh)
    geometry = display['geometry'].item()
    if geometry != 'FR3 + Robotiq 2F-85':
        raise ValueError('Expected the FR3 + Robotiq rig from scene_mesh.py')
    display_vertices = display['vertices']
    display_faces = display['faces']
    display_colors = display['colors']
    joints = d['joints']
    depth = np.nan_to_num(d['depth'], posinf=0., neginf=0.)
    init = d['initial']
    candidates = len(init)

    def vmesh(i):
        m = trimesh.Trimesh(vertices=display_vertices[i], faces=display_faces, process=False,
                            vertex_colors=display_colors)
        return m, make_mesh_tensors(m, device='cuda')

    def raster(ts, mt, k=K, h=H, w=W):
        colors, deps, _ = nvdiffrast_render(K=k, H=h, W=w, ob_in_cams=poses_t(ts), glctx=gl,
                                           mesh_tensors=mt, use_light=True, light_dir=np.array([.5, .65, 1.]),
                                           w_ambient=.65, w_diffuse=.45)
        return colors.cpu().numpy(), deps.cpu().numpy()

    def pair(i, ts, m, mt, mode):
        # Apply the same crop protocols as the replay (clamped for refine,
        # legacy for scoring), but to the display robot's geometry.
        k = poses_t(ts)
        x = compute_crop_window_tf_batch_protocol(pts=m.vertices, H=H, W=W, poses=k, K=K,
                                                  crop_ratio=1.2, out_size=(160, 160), mesh_diameter=diameter,
                                                  mesh_centroid=m.centroid, crop_mode=mode)
        color, render = raster(ts, mt)
        r = kt.warp_perspective(poses_t(render)[:, None], x, (160, 160), mode='nearest', align_corners=False)
        o = kt.warp_perspective(poses_t(depth[i])[None, None].expand(len(ts), -1, -1, -1), x,
                                (160, 160), mode='nearest', align_corners=False)
        return render, r[:, 0].cpu().numpy(), o[:, 0].cpu().numpy(), x.cpu().numpy(), color8(color, render)

    m0 = selection_mesh.compute_trimesh(joints[0])
    v0, vt = vmesh(0)
    ref_icp = np.asarray(meta['result']['pose_icp'])
    geom = frame0['geometric'][0]
    verts = m0.vertices[::max(1, len(m0.vertices) // 1024)]
    true = verts @ ref_icp[:3, :3].T + ref_icp[:3, 3]
    pred = np.einsum('ijk,nk->inj', steps[:, :, :3, :3].reshape(-1, 3, 3), verts)
    pred += steps[:, :, None, :3, 3].reshape(-1, 1, 3)
    errors = np.linalg.norm(pred - true, axis=-1).mean(-1).reshape(steps.shape[:2])
    # A retained candidate with observable starting misalignment, visible in
    # camera, that nevertheless converges. Use the actual 0/1/3/6/10 states.
    eligible = np.where(saved & (errors[-1] < .065) & (errors[0] < .55) & (errors[0] > .08))[0]
    if len(eligible) == 0:
        eligible = np.flatnonzero(saved)
    hero = int(eligible[np.argmax(geom[eligible] - 2 * errors[-1, eligible] - abs(errors[0, eligible] - .24))])
    rng = np.random.default_rng(45)
    good = np.flatnonzero(saved & (np.arange(candidates) != hero))
    wrong = np.flatnonzero(~saved & (geom > 0) & (errors[-1] < .65) & (errors[-1] > .12))
    pool_show = np.array([hero, *rng.choice(wrong, min(2, len(wrong)), replace=False),
                          *rng.choice(good, 2, replace=False)])
    ri = np.array([0, 1, 3, 6, len(steps) - 1])
    rd, rc, oc, xf, rgba = pair(0, steps[ri, hero], v0, vt, 'clamped')

    # The recorded reference transform is only a display classification aid.
    # Rasterized component IDs never supply measured-depth values.
    components = display['component']
    part = poses_t(components)
    # One side view of the same articulated Robotiq. The viewing direction
    # separates its jaws even when the recorded camera sees them edge-on.
    # This is only a detail inset; every comparison still uses its input pose.
    fingers = np.all(components[display_faces] == 2, axis=1)
    gripper_mesh = dict(vt, faces=vt['faces'][torch.from_numpy(fingers).cuda()].contiguous())
    # The fingers open along local Y (the linkage joints rotate about X).
    view_z = np.array([.97, -.20, -.13])
    view_z /= np.linalg.norm(view_z)
    view_x = np.cross([0., 0., 1.], view_z)
    view_x /= np.linalg.norm(view_x)
    hand_camera = np.eye(4)
    hand_camera[:3, :3] = [view_x, np.cross(view_z, view_x), view_z]
    hand_camera[:3, 3] = [0., 0., .37] - hand_camera[:3, :3] @ [0., 0., .082]
    hand_pose = hand_camera @ np.linalg.inv(display['gripper_frame'][0])
    hand_k = np.array([[580., 0., 160.], [0., 580., 160.], [0., 0., 1.]])
    hand_rgb, hand_depth = raster(hand_pose[None], gripper_mesh, hand_k, h=320, w=320)
    detail = color8(hand_rgb[0], hand_depth[0])
    labels_by_frame = []
    for i in range(int(d['init_frames'])):
        _, mt = vmesh(i) if i else (v0, vt)
        mt = dict(mt, vertex_color=(part / 4)[:, None].expand(-1, 3).contiguous())
        color, zref, _ = nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=poses_t(d['gt'][None]),
                                            glctx=gl, mesh_tensors=mt, use_light=False)
        segmentation = np.rint(color[0, ..., 0].cpu().numpy() * 4).astype('uint8')
        labels, distance = classify(depth[i], zref[0].cpu().numpy(), segmentation,
                                    K, d['gt'], a.table_z)
        labels_by_frame.append(labels)
        if i == 0:
            # Restrict the background budget to the image area the refiner
            # panel visits, not the surrounding recording outside that view.
            yy, xx = np.where((rd > .001).any(axis=0) | (labels != 0))
            region = (max(0, int(xx.min())-82), max(0, int(yy.min())-40),
                      min(W, int(xx.max())+83), min(H, int(yy.max())+100))
            robot, parts, background = sample_measured(depth[i], K, labels, distance, region)
    print('Display sample [arm, gripper, bracket, camera]:', np.bincount(parts, minlength=5)[1:].tolist(),
          '; background:', len(background))
    np.savez_compressed(a.dump / 'observed_display.npz', robot=robot, components=parts,
                        background=background, init_components=np.stack(labels_by_frame))
    np.savez_compressed(a.dump / 'refine_display.npz', hero=hero, iters=ri, full_depth=rd,
                        predicted=rc, observed=oc, crop_xf=xf, predicted_rgba=rgba, geometry=geometry,
                        wrist_rgba=detail,
                        pool_show=pool_show, survive=saved[pool_show], total=candidates,
                        survivors=int(saved.sum()))

    # Save six actual grid orientations, chosen to be distinct both in 3D
    # and on screen. Pair early box seeds with their actual translated copies.
    grid = d['rotation_grid'][:, :3, :3]
    assert len(init) == 2 * len(grid) and np.allclose(init[:len(grid), :3, :3], grid)
    assert np.allclose(init[len(grid):, :3, :3], grid)
    select = far_sample(grid, hero % len(grid), 9)
    demo = select[:6]
    pool_ids = np.column_stack([select, select + len(grid)]).ravel()
    snapped = init[demo].copy()
    center = d['change_center']
    snapped[:, :3, 3] = center - snapped[:, :3, :3] @ d['centroid']

    # Pull back and recenter the *display* camera. The same view is applied to
    # the untouched poses and motion points, and every silhouette fits the frame.
    hd, wd = 436, 568
    focal = 455.
    display_k = np.array([[focal, 0., wd/2], [0., focal, hd/2], [0., 0., 1.]], np.float32)
    shift = np.array([-center[0], -center[1], 1.22 - center[2]])
    show = np.concatenate([snapped, init[pool_ids]])
    show[:, :3, 3] += shift
    rgb_c, dep_c = raster(show, vt, display_k, hd, wd)
    pixels = dep_c > .001
    assert pixels.any(axis=(1, 2)).all()
    assert not (pixels[:, (0,-1)].any() or pixels[:, :, (0,-1)].any()), 'Candidate render clipped'

    # Decompose each highlighted orientation exactly as build_rotation_grid:
    # the stored view is camera-in-base, and roll is about its optical axis.
    views = d['views']
    view_ids = np.argmax((-grid[demo, 2]) @ views[:, :3, 3].T, axis=1)
    local_roll = views[view_ids, :3, :3].transpose(0, 2, 1) @ grid[demo].transpose(0, 2, 1)
    degrees = np.rint(np.degrees(np.arctan2(local_roll[:, 1, 0], local_roll[:, 0, 0]))).astype(int) % 360
    assert np.all(degrees % 30 == 0)

    kc = K.copy() / 2
    kc[2, 2] = 1
    rr, dd = raster(full[pool_show], vt, kc, H // 2, W // 2)
    shapes = color8(rgb_c, dep_c)
    np.savez_compressed(a.dump / 'candidates_display.npz', ids=demo, pool_ids=pool_ids, snapped=snapped,
                        view_ids=view_ids, roll_deg=degrees, display_k=display_k, shift=shift,
                        demo=shapes[:len(demo)], pool=shapes[len(demo):], refine_thumbs=color8(rr, dd))

    if a.score_step:
        si = a.score_step
    else:
        for si in range(len(joints), int(d['init_frames']), -1):
            with np.load(a.dump / f'pool_{si:02}.npz') as test:
                if test['anchor'] == test['leader']:
                    break
        else:
            raise RuntimeError('No update adopted its leader after initialization; choose --score-step explicitly')
    pool = np.load(a.dump / f'pool_{si:02}.npz')
    win = int(pool['leader'])
    vis = pool['visible']
    newest = np.flatnonzero(vis[:, win])
    # Contrast a candidate that looks plausible on an early view but falls
    # behind on the other configurations. Selection is for display only.
    raw = pool['geometric']
    fz = pool['fused']
    zi = newest[0]
    alive = pool['eligible'] & (vis[newest].sum(0) >= min(3, len(newest))) & (raw[zi] > 0)
    delta = raw[newest, win, None] - raw[newest]
    later = np.max(np.where(np.isfinite(delta[1:]), delta[1:], -np.inf), axis=0)
    util = later - .25 * np.abs(delta[0])
    # Prefer two candidates born on the same frame, so their complete score
    # histories are measured on the same configurations.
    same_age = pool['birth'] == pool['birth'][win]
    plausible = alive & same_age & (np.abs(delta[0]) < .22) & (fz < fz[win] - .17)
    plausible &= np.all((raw[newest] > .10) & vis[newest], axis=0)
    util[~plausible] = -np.inf
    if not np.isfinite(util).any():
        util = np.where(alive & (np.arange(len(fz)) != win), fz, -np.inf)
    other = int(np.argmax(util))
    compare = newest[vis[newest, other]]
    if len(compare) < 3:
        raise RuntimeError('Need three shared scored frames for comparison')
    middle = compare[1:-1]
    middle = middle[np.argmax(raw[middle, win] - raw[middle, other])]
    use_frames = np.array([compare[0], middle, compare[-1]])
    cand = [other, win]
    crop_res, crop_for, crop_back, crop_map = [], [], [], []
    for i in use_frames:
        mesh, mt = vmesh(i)
        pred, c, o, x, _ = pair(i, pool['poses'][cand], mesh, mt, None)
        res = np.where((c > .001) & (o > .001), np.abs(c - o), np.nan)
        crop_res.append(res)
        print(f'Frame {i+1}: display median residuals [A, B] (cm) '
              f'{np.round(np.nanmedian(res, axis=(1, 2))*100, 2).tolist()}; '
              f'replay geometric scores {np.round(raw[i, cand], 3).tolist()}')
        crop_for.append(pred)
        crop_back.append(c)
        crop_map.append(x)
    np.savez_compressed(a.dump / 'score_display.npz', step=si, ids=cand, frames=use_frames,
                        score_columns=np.flatnonzero(vis[:, cand].any(axis=1)),
                        render=np.array(crop_for), geometry=geometry,
                        residual_crop=np.array(crop_res), crop_pred=np.array(crop_back), crop_xf=np.array(crop_map),
                        winner_pose=pool['poses'][win], anchor=pool['anchor'], leader=win)
    print(f'Refinement: candidate {hero+1}/{candidates}, {saved.sum()} kept. First/last: {errors[[0,-1],hero]} m')
    print(f'Verification: update {si}; frames {use_frames.tolist()}; comparison #{other+1} vs #{win+1}, '
          f'fused scores {fz[cand].tolist()} (anchor #{int(pool["anchor"])+1})')


if __name__ == '__main__':
    main()
