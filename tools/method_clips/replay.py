#!/usr/bin/env python3
"""Record intermediates from the offline replay of an in-house HECK episode.

Use with robot-depth-calib 33802dc on PYTHONPATH. Hooks copy tensors from the
release without changing the candidate pool, random stream or model calls.
"""
import argparse
import dataclasses
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from depthcalib import online, pointcloud_nets as nets
from depthcalib.fp_utils import sample_views_icosphere


def cpu(x):
    return x.detach().cpu().numpy().copy()


def sha256(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def json_default(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if torch.is_tensor(x):
        return cpu(x).tolist()
    raise TypeError(type(x))


class Recorder:
    def __init__(self, cal, out):
        self.cal, self.out = cal, out
        self.params = {}
        self.iters, self.points = [], []
        self.current_iters = None
        self.t = 0

    def hooks(self, stack):
        cal = self.cal
        original_mask = online.temporal_change_mask
        original_refine = cal._refine
        original_step = cal._step
        original_pair = nets.render_and_sample_pointclouds
        original_init = cal._initial_hypotheses
        original_fuse = online._fuse_masked
        fused = []

        def motion(depths, *args, **kwargs):
            mask, box, z = original_mask(depths, *args, **kwargs)
            if box is not None and 'change_mask' not in self.params:
                uv = (box[:2] + box[2:]) / 2
                self.params.update(change_mask=mask, change_box=box,
                                   change_center=np.linalg.solve(cal._st['K'], [*uv, 1]) * z,
                                   init_frames=len(depths))
            return mask, box, z

        def init(frames, K, mesh, mt):
            hyps, info = original_init(frames, K, mesh, mt)
            self.params.update(initial=cpu(hyps), centroid=mesh.centroid.copy(),
                               init_info=np.array(info))
            print(info, flush=True)
            return hyps, info

        def pair(poses, *args, **kwargs):
            a, b = original_pair(poses, *args, **kwargs)
            if self.current_iters is not None:
                self.current_iters.append(cpu(poses))
                if self.t == 1:
                    self.points.append(np.stack([cpu(a[:, :3]), cpu(b[:, :3])], axis=1))
                    print(f'First-frame refinement render {len(self.current_iters)}', flush=True)
            return a, b

        def refine(hyps, n_iter, *args, **kwargs):
            self.current_iters = poses = []
            try:
                result = original_refine(hyps, n_iter, *args, **kwargs)
                poses.append(cpu(result))
            finally:
                self.current_iters = None
            if self.t == 1:
                self.iters = poses
            np.savez(self.out / f'new_{self.t:02}', initial=poses[0], refined=poses[-1],
                     iterations=np.stack(poses))
            return result

        def fuse(R, vis, floor=True):
            result = original_fuse(R, vis, floor=floor)
            # Reproduce the internal normalization for the dump, and check the
            # medians against the real function before writing the columns.
            good = np.isfinite(R) & ((R > -0.999) if floor else True)
            Z = np.full(R.shape, np.nan, dtype=np.float64)
            for j, row in enumerate(np.asarray(R, dtype=np.float64)):
                sample = row[good[j] & vis[j]]
                m = np.median(sample) if sample.size else 0.
                mad = np.median(np.abs(sample - m)) if sample.size else 1.
                z = np.where(good[j], np.clip((row - m) / max(mad, 1e-6), -8, 8), -8.)
                Z[j, vis[j]] = z[vis[j]]
            checked = np.full(Z.shape[1], -np.inf)
            ok = np.isfinite(Z).any(0)
            checked[ok] = np.nanmedian(Z[:, ok], axis=0)
            np.testing.assert_allclose(checked, result)
            fused.append((R.copy(), Z, result.copy(), vis.copy()))
            return result

        def step(*args, **kwargs):
            self.t += 1
            fused.clear()
            result = original_step(*args, **kwargs)
            state = cal._st
            (g, gn, gm, visible), (l, ln, lm, _) = fused
            poses = state['pool']
            # Scored columns were eligible before post-score pruning. A pose
            # that was already pruned can still have stale entries in old rows.
            avail = np.isfinite(poses).all((1, 2)) & visible[-1]
            rg = online._rank01m(gm, avail)
            rl = online._rank01m(lm, avail)
            rank = (rg + rl) / 2
            np.savez(self.out / f'pool_{self.t:02}', poses=poses, birth=state['birth'],
                     geometric=g, geometric_z=gn, geometric_median=gm, geometric_rank=rg,
                     learned=l, learned_z=ln, learned_median=lm, learned_rank=rl,
                     visible=visible, eligible=avail, fused=rank, retained=state['pool_alive'],
                     guaranteed=state['G'], leader=np.argmax(rank), anchor=state['anchor'])
            return result

        for obj, attr, hook in [(online, 'temporal_change_mask', motion),
                                (online, '_fuse_masked', fuse), (cal, '_step', step),
                                (cal, '_initial_hypotheses', init), (cal, '_refine', refine),
                                (nets, 'render_and_sample_pointclouds', pair)]:
            stack.enter_context(patch.object(obj, attr, hook))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('episode', type=Path, help='directory containing the recorded episode')
    p.add_argument('out', type=Path)
    p.add_argument('--refiner', type=Path, required=True, help='refiner checkpoint path')
    p.add_argument('--scorer', type=Path, required=True, help='scorer checkpoint path')
    p.add_argument('--frames', type=int, default=11, help='number of recorded frames to replay')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((a.episode / 'policy_depthcalib_real_summary.json').read_text())
    metrics = json.loads((a.episode / 'metrics.json').read_text())
    if summary.get('flip_camera_180'):
        raise ValueError('Expected the unflipped recording used for the paper replay')
    K = np.asarray(summary['intrinsics'], dtype=np.float32)
    gt = np.asarray(metrics['gt_base_to_cam'], dtype=np.float64)
    frames = []
    for i in range(a.frames):
        prefix = a.episode / 'frames' / f'{i:04d}'
        frames.append(dict(qpos=np.asarray(json.loads(prefix.with_name(prefix.name + '_meta.json').read_text())['qpos'], np.float64),
                           depth=np.load(prefix.with_name(prefix.name + '_depth.npy')).astype(np.float32)))
    config = online.OnlineConfig(frames=4, change_z_sweep=(), online_K=256, icp=True,
                                 init_min_frames=3, init_max_frames=8, verbose=True)
    cal = online.Calibrator(str(a.refiner), str(a.scorer), robot='panda_hand',
                            icp_robot='fr3_robotiq', cfg=config)
    rec = Recorder(cal, a.out)
    torch.manual_seed(0)
    state = cal.start(K, gt=gt)  # GT used only to measure error, not to initialize or score.
    with ExitStack() as stack:
        rec.hooks(stack)
        for i, fr in enumerate(frames):
            print(f'Recorded frame {i}', flush=True)
            cal.update(fr, state=state)
    result = cal.finish(state=state)
    np.savez_compressed(a.out / 'motion.npz', **rec.params,
                        K=K, gt=gt, depth=np.stack([f['depth'] for f in frames]),
                        joints=np.stack([f['qpos'] for f in frames]),
                        views=sample_views_icosphere(n_views=config.grid_views),
                        rotation_grid=cal.rotation_grid)
    np.save(a.out / 'iterations.npy', np.stack(rec.iters))
    np.save(a.out / 'network_points.npy', np.stack(rec.points))
    info = dict(weights={'refiner': sha256(a.refiner), 'scorer': sha256(a.scorer)},
                config=dataclasses.asdict(config), mesh_diameter=cal.mesh_diameter,
                result=result, reference_live=metrics.get('final'),
                init=str(rec.params['init_info']))
    (a.out / 'episode.json').write_text(json.dumps(info, default=json_default, indent=2) + '\n')
    print(f'Rank-fusion ADD: {result["add_pose"] * 100:.2f} cm; ICP: {result["add_pose_icp"] * 100:.2f} cm', flush=True)


if __name__ == '__main__':
    main()
